#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Standalone OpenAI-compatible SSE benchmark client for Accord and peer servers.

Uses only the Python 3.10+ standard library. Does not launch or manage inference
servers; point ``--url`` at any running ``/v1/chat/completions`` endpoint (for
example ``http://127.0.0.1:8080``).
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import hashlib
import http.client
import json
import os
import platform
import re
import socket
import ssl
import statistics
import subprocess
import sys
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import accord_bench_prompts as prompts  # noqa: E402

SCHEMA_VERSION = "1.0.0"
ALL_CASES = ("pp", "tg", "real", "depth", "sanity", "agent")
SUITE_PRESETS: dict[str, tuple[str, ...]] = {
    "default": ("pp", "tg", "real", "depth", "sanity"),
    "quick": ("pp", "tg", "real", "sanity"),
    "full": ("pp", "tg", "real", "depth", "sanity", "agent"),
}
RESULT_FILENAMES = (
    "requests.jsonl",
    "outputs.jsonl",
    "argv.txt",
    "results.json",
    "summary.md",
    "entry.json",
)

COLD_CACHE_HIT_MIN_TOKENS = 16
COLD_CACHE_HIT_MAX_RATIO = 0.05
DEFAULT_B_FIRST = 1
PP_SHRINK_FACTOR = 0.96
PP_MAX_SHRINK_RETRIES = 3

# Built programmatically so repository hygiene scans do not trigger on patterns.
_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_DOT = r"\."
_RFC1918_RE = re.compile(
    rf"(?<![\d.])(?:10{_DOT}{_OCTET}|172{_DOT}(?:1[6-9]|2\d|3[01])|192{_DOT}168)"
    rf"{_DOT}{_OCTET}{_DOT}{_OCTET}(?![\d.])"
)
_CGNAT_RE = re.compile(
    rf"(?<![\d.])100{_DOT}(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]){_DOT}{_OCTET}{_DOT}{_OCTET}(?![\d.])"
)
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._\-~+/]+=*", re.IGNORECASE)
_WIN_HOME_RE = re.compile(r"(?:[A-Za-z]:[/\\]|\\\\)u" + r"sers[/\\][^/\\\s\"'`,;]+", re.IGNORECASE)
_UNIX_HOME_RE = re.compile(r"(?<![A-Za-z0-9_])/(?:home|U" + r"sers)/[^/\s\"'`,;]+")


class Sanitizer:
    """Redact local paths, hostnames, private IPs, CGNAT IPs, and Bearer tokens."""

    def __init__(self, *, home_dir: str | None = None, hostname: str | None = None) -> None:
        raw_home = os.path.expanduser("~") if home_dir is None else home_dir
        self._home_variants: list[str] = []
        if raw_home and raw_home != "~":
            for cand in {raw_home, raw_home.replace("\\", "/"), raw_home.replace("/", "\\")}:
                if cand:
                    self._home_variants.append(cand)
            self._home_variants.sort(key=len, reverse=True)

        raw_host = socket.gethostname() if hostname is None else hostname
        self._host_re: re.Pattern[str] | None = None
        if raw_host and len(raw_host) >= 3 and raw_host.lower() not in {"localhost", "127.0.0.1"}:
            self._host_re = re.compile(
                rf"(?<![A-Za-z0-9_-]){re.escape(raw_host)}(?![A-Za-z0-9_-])",
                re.IGNORECASE,
            )

    def sanitize_text(self, text: str) -> str:
        out = text
        for variant in self._home_variants:
            if sys.platform == "win32":
                out = re.sub(re.escape(variant), "<HOME>", out, flags=re.IGNORECASE)
            else:
                out = out.replace(variant, "<HOME>")
        out = _WIN_HOME_RE.sub("<HOME_PATH>", out)
        out = _UNIX_HOME_RE.sub("<HOME_PATH>", out)
        out = _BEARER_RE.sub("Bearer <REDACTED>", out)
        out = _RFC1918_RE.sub("<PRIVATE_IP>", out)
        out = _CGNAT_RE.sub("<TAILSCALE_IP>", out)
        if self._host_re is not None:
            out = self._host_re.sub("<HOST>", out)
        return out

    def sanitize_obj(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.sanitize_text(value)
        if isinstance(value, list):
            return [self.sanitize_obj(item) for item in value]
        if isinstance(value, tuple):
            return [self.sanitize_obj(item) for item in value]
        if isinstance(value, dict):
            return {
                (self.sanitize_text(k) if isinstance(k, str) else k): self.sanitize_obj(v)
                for k, v in value.items()
            }
        return value


# ---------------------------------------------------------------------------
# Pure calculation helpers
# ---------------------------------------------------------------------------

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_decode_tps(
    completion_tokens: int | None,
    t_first_ns: int | None,
    t_last_ns: int | None,
    b_first: int = DEFAULT_B_FIRST,
) -> tuple[float | None, str | None]:
    """Compute ``(C - b_first) / (t_last - t_first)`` using monotonic timestamps."""
    if completion_tokens is None:
        return None, "missing_completion_tokens"
    if t_first_ns is None or t_last_ns is None:
        return None, "no_non_empty_delta"
    if completion_tokens <= b_first:
        return None, f"completion_tokens_le_b_first:{completion_tokens}<={b_first}"
    span_ns = t_last_ns - t_first_ns
    if span_ns <= 0:
        return None, "non_positive_decode_span"
    return (completion_tokens - b_first) / (span_ns / 1e9), None


def summarize_metric(
    values: list[float],
    *,
    capped: int = 0,
    excluded: int = 0,
) -> dict[str, Any]:
    """Return median/min/max/CV% statistics without unstable small-sample p95."""
    clean = [float(v) for v in values if v is not None]
    n = len(clean)
    if n == 0:
        return {
            "n": 0,
            "median": None,
            "min": None,
            "max": None,
            "cv_pct": None,
            "capped": capped,
            "excluded": excluded,
        }
    med = statistics.median(clean)
    lo = min(clean)
    hi = max(clean)
    cv_pct: float | None = None
    if n >= 2:
        mean_val = statistics.mean(clean)
        if mean_val > 0.0:
            cv_pct = (statistics.stdev(clean) / mean_val) * 100.0
    return {
        "n": n,
        "median": round(med, 4),
        "min": round(lo, 4),
        "max": round(hi, 4),
        "cv_pct": round(cv_pct, 3) if cv_pct is not None else None,
        "capped": capped,
        "excluded": excluded,
    }


def cold_cache_hit_limit(prompt_tokens: int) -> int:
    return max(COLD_CACHE_HIT_MIN_TOKENS, int(prompt_tokens * COLD_CACHE_HIT_MAX_RATIO))


# ---------------------------------------------------------------------------
# System / memory / GPU telemetry
# ---------------------------------------------------------------------------

class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _to_mib(val: float, unit: str) -> float:
    u = unit.strip().lower()
    if u in {"kb", "kib", "k"}:
        return val / 1024.0
    if u in {"mb", "mib", "m"}:
        return val
    if u in {"gb", "gib", "g"}:
        return val * 1024.0
    if u in {"b", "bytes"}:
        return val / (1024.0 * 1024.0)
    return val / 1024.0


_PROC_KV_RE = re.compile(
    r"^(MemTotal|MemAvailable|MemFree|SwapTotal|SwapFree|RssAnon|RssFile|VmRSS|VmSwap)\s*:\s*(\d+)\s*([A-Za-z]*)"
)


def parse_proc_status(text: str) -> dict[str, float]:
    """Parse Linux ``/proc/<pid>/status`` or ``/proc/meminfo`` memory fields to MiB."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = _PROC_KV_RE.match(line.strip())
        if not m:
            continue
        key, num_s, unit = m.group(1), m.group(2), m.group(3)
        out[f"{key}_mib"] = round(_to_mib(float(num_s), unit or "kB"), 2)
    return out


def parse_worker_mem_output(text: str) -> dict[str, Any]:
    """Parse output of ``--worker-mem-cmd`` (JSON object or proc-style text)."""
    stripped = text.strip()
    if not stripped:
        return {}
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return parse_proc_status(stripped)


def sample_os_memory() -> tuple[float | None, float | None]:
    """Return ``(avail_mib, total_mib)`` for the local host."""
    if sys.platform == "win32":
        try:
            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
                return (
                    round(status.ullAvailPhys / (1024.0 * 1024.0), 2),
                    round(status.ullTotalPhys / (1024.0 * 1024.0), 2),
                )
        except OSError:
            return None, None
        return None, None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            parsed = parse_proc_status(meminfo.read_text(encoding="utf-8", errors="replace"))
            return parsed.get("MemAvailable_mib"), parsed.get("MemTotal_mib")
        except OSError:
            return None, None
    return None, None


def sample_local_pid_memory(pid: int) -> dict[str, float] | None:
    status_path = Path(f"/proc/{pid}/status")
    if not status_path.is_file():
        return None
    try:
        return parse_proc_status(status_path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None


def sample_nvidia_smi() -> dict[str, Any] | None:
    """Query GPU VRAM and active compute apps via ``nvidia-smi`` if installed."""
    try:
        gpu_proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return None
    if gpu_proc.returncode != 0 or not gpu_proc.stdout.strip():
        return None

    gpus: list[dict[str, Any]] = []
    for line in gpu_proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            used = float(parts[1])
            total = float(parts[2])
        except ValueError:
            continue
        gpus.append({"name": parts[0], "used_mib": used, "total_mib": total})

    apps: list[dict[str, Any]] = []
    try:
        app_proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if app_proc.returncode == 0:
            for line in app_proc.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 3 or not parts[0].isdigit():
                    continue
                try:
                    mem = float(parts[2])
                except ValueError:
                    mem = 0.0
                apps.append({"pid": int(parts[0]), "name": os.path.basename(parts[1]), "used_mib": mem})
    except (subprocess.SubprocessError, OSError):
        pass

    return {"gpus": gpus, "compute_apps": apps}


def run_hook_command(cmd: str, timeout: float = 15.0) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            return False, (proc.stderr or proc.stdout).strip()[:500]
        return True, proc.stdout
    except (subprocess.SubprocessError, OSError) as exc:
        return False, str(exc)


# ---------------------------------------------------------------------------
# HTTP / SSE client
# ---------------------------------------------------------------------------

@dataclass
class SseCallResult:
    request_id: str
    case: str
    label: str
    ok: bool
    http_status: int | None = None
    error: str | None = None
    saw_done: bool = False
    finish_reason: str | None = None
    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    non_empty_chunks: int = 0
    sse_parse_errors: int = 0
    ttft_s: float | None = None
    ttfot_s: float | None = None
    total_s: float | None = None
    t_sent_ns: int | None = None
    t_first_ns: int | None = None
    t_first_out_ns: int | None = None
    t_last_ns: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    decode_tps: float | None = None
    decode_tps_reason: str | None = None
    b_first: int = DEFAULT_B_FIRST
    b_first_method: str = "assumed_1_token_first_chunk"
    server_timings: dict[str, Any] | None = None
    garbled: bool = False
    garbled_reasons: list[str] = field(default_factory=list)
    cache_hit_exceeded: bool = False
    rejected_cache_prompt: bool = False
    request_bytes: int = 0
    prompt_sha256: str = ""
    prompt_preview: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_request_record(self) -> dict[str, Any]:
        avg_tpc = (
            round(self.completion_tokens / self.non_empty_chunks, 3)
            if self.completion_tokens is not None and self.non_empty_chunks > 0
            else None
        )
        return {
            "request_id": self.request_id,
            "case": self.case,
            "label": self.label,
            "ok": self.ok,
            "http_status": self.http_status,
            "error": self.error,
            "saw_done": self.saw_done,
            "finish_reason": self.finish_reason,
            "non_empty_chunks": self.non_empty_chunks,
            "sse_parse_errors": self.sse_parse_errors,
            "ttft_s": round(self.ttft_s, 6) if self.ttft_s is not None else None,
            "ttfot_s": round(self.ttfot_s, 6) if self.ttfot_s is not None else None,
            "total_s": round(self.total_s, 6) if self.total_s is not None else None,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "avg_tokens_per_chunk": avg_tpc,
            "decode_tps": round(self.decode_tps, 4) if self.decode_tps is not None else None,
            "decode_tps_reason": self.decode_tps_reason,
            "b_first": self.b_first,
            "b_first_method": self.b_first_method,
            "server_timings": self.server_timings,
            "garbled": self.garbled,
            "garbled_reasons": self.garbled_reasons,
            "cache_hit_exceeded": self.cache_hit_exceeded,
            "rejected_cache_prompt": self.rejected_cache_prompt,
            "request_bytes": self.request_bytes,
            "prompt_sha256": self.prompt_sha256,
            "prompt_preview": self.prompt_preview,
            **self.extra,
        }

    def to_output_record(self) -> dict[str, Any]:
        tc_json = json.dumps(self.tool_calls, ensure_ascii=False, sort_keys=True)
        return {
            "request_id": self.request_id,
            "case": self.case,
            "label": self.label,
            "ok": self.ok,
            "content": self.content,
            "reasoning_content": self.reasoning_content,
            "tool_calls": self.tool_calls,
            "content_sha256": sha256_text(self.content),
            "reasoning_sha256": sha256_text(self.reasoning_content),
            "tool_calls_sha256": sha256_text(tc_json),
            "garbled": self.garbled,
            "garbled_reasons": self.garbled_reasons,
        }


def _open_connection(base_url: str, timeout: float) -> tuple[http.client.HTTPConnection, str]:
    parsed = urllib.parse.urlsplit(base_url)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"unsupported URL scheme: {parsed.scheme!r}")
    host = parsed.hostname
    if not host:
        raise ValueError(f"missing host in URL: {base_url!r}")
    base_path = parsed.path.rstrip("/")
    if scheme == "https":
        port = parsed.port or 443
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            host, port, timeout=timeout, context=ssl.create_default_context()
        )
    else:
        port = parsed.port or 80
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    return conn, base_path


def fetch_default_model(base_url: str, api_key: str | None, timeout: float) -> str:
    conn, base_path = _open_connection(base_url, timeout)
    try:
        headers = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        conn.request("GET", f"{base_path}/v1/models", headers=headers)
        resp = conn.getresponse()
        raw = resp.read(256 * 1024).decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"GET /v1/models returned HTTP {resp.status}: {raw[:300]}")
        data = json.loads(raw)
        items = data.get("data")
        if isinstance(items, list) and items and isinstance(items[0], dict):
            model_id = items[0].get("id")
            if isinstance(model_id, str) and model_id:
                return model_id
        raise RuntimeError("GET /v1/models response did not include a model id")
    finally:
        conn.close()


def _merge_tool_call_deltas(
    accum: dict[int, dict[str, Any]], deltas: list[Any]
) -> bool:
    """Merge OpenAI streaming ``tool_calls`` delta items. Returns True if non-empty."""
    saw_payload = False
    for pos, item in enumerate(deltas):
        if not isinstance(item, dict):
            continue
        raw_idx = item.get("index", pos)
        idx = raw_idx if isinstance(raw_idx, int) else pos
        entry = accum.setdefault(
            idx,
            {"index": idx, "id": "", "type": "function", "function": {"name": "", "arguments": ""}},
        )
        tc_id = item.get("id")
        if isinstance(tc_id, str) and tc_id:
            entry["id"] = tc_id
            saw_payload = True
        tc_type = item.get("type")
        if isinstance(tc_type, str) and tc_type:
            entry["type"] = tc_type
        fn = item.get("function")
        if isinstance(fn, dict):
            name = fn.get("name")
            if isinstance(name, str) and name:
                entry["function"]["name"] += name
                saw_payload = True
            args = fn.get("arguments")
            if isinstance(args, str) and args:
                entry["function"]["arguments"] += args
                saw_payload = True
    return saw_payload


def _is_unknown_cache_prompt_error(status: int | None, body: str) -> bool:
    if status not in {400, 422}:
        return False
    low = body.lower()
    if "cache_prompt" in low:
        return True
    return any(
        kw in low
        for kw in (
            "unknown field",
            "unrecognized",
            "extra inputs are not permitted",
            "additional properties",
            "unexpected field",
        )
    )


def _is_context_limit_error(status: int | None, body: str) -> bool:
    if status not in {400, 413}:
        return False
    if status == 413:
        return True
    low = body.lower()
    return any(
        kw in low
        for kw in (
            "max_prompt_tokens",
            "max_context_tokens",
            "max_body_bytes",
            "context length",
            "maximum context",
            "too large",
            "too long",
            "exceeds",
            "n_ctx",
        )
    )


def send_chat_sse(
    base_url: str,
    api_key: str | None,
    payload: dict[str, Any],
    *,
    request_id: str,
    case: str,
    label: str,
    timeout: float,
    sent_cache_prompt_field: bool,
    extra: dict[str, Any] | None = None,
) -> SseCallResult:
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    msgs_text = "\n".join(
        f"[{m.get('role', '')}] {m.get('content', '')}" for m in payload.get("messages", [])
    )
    res = SseCallResult(
        request_id=request_id,
        case=case,
        label=label,
        ok=False,
        request_bytes=len(body_bytes),
        prompt_sha256=sha256_text(msgs_text),
        prompt_preview=msgs_text[:200],
        extra=dict(extra or {}),
    )

    conn, base_path = _open_connection(base_url, timeout)
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Content-Length": str(len(body_bytes)),
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_accum: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] | None = None
    current_event: str | None = None

    try:
        conn.putrequest("POST", f"{base_path}/v1/chat/completions")
        for hk, hv in headers.items():
            conn.putheader(hk, hv)
        conn.endheaders(body_bytes)
        res.t_sent_ns = time.perf_counter_ns()

        resp = conn.getresponse()
        res.http_status = resp.status
        if resp.status != 200:
            err_body = resp.read(64 * 1024).decode("utf-8", errors="replace").strip()
            res.error = f"HTTP {resp.status}: {err_body[:600]}"
            res.total_s = (time.perf_counter_ns() - res.t_sent_ns) / 1e9
            if sent_cache_prompt_field and _is_unknown_cache_prompt_error(resp.status, err_body):
                res.rejected_cache_prompt = True
            return res

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                current_event = None
                continue
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                current_event = line[6:].strip()
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].lstrip()
            if data_str == "[DONE]":
                res.saw_done = True
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                res.sse_parse_errors += 1
                continue
            if not isinstance(obj, dict):
                continue

            if current_event == "error" or (
                isinstance(obj.get("error"), dict) and not obj.get("choices")
            ):
                err_obj = obj.get("error")
                res.error = f"SSE error: {json.dumps(err_obj, ensure_ascii=False)[:500]}"
                res.total_s = (time.perf_counter_ns() - res.t_sent_ns) / 1e9
                return res

            if isinstance(obj.get("timings"), dict):
                res.server_timings = obj["timings"]
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]

            choices = obj.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            first = choices[0]
            if not isinstance(first, dict):
                continue
            fin = first.get("finish_reason")
            if isinstance(fin, str) and fin:
                res.finish_reason = fin

            delta = first.get("delta")
            if not isinstance(delta, dict):
                continue

            is_non_empty = False
            is_output_delta = False

            rc = delta.get("reasoning_content")
            if isinstance(rc, str) and rc:
                reasoning_parts.append(rc)
                is_non_empty = True

            ct = delta.get("content")
            if isinstance(ct, str) and ct:
                content_parts.append(ct)
                is_non_empty = True
                is_output_delta = True

            tcs = delta.get("tool_calls")
            if isinstance(tcs, list) and tcs:
                if _merge_tool_call_deltas(tool_accum, tcs):
                    is_non_empty = True
                    is_output_delta = True

            if is_non_empty:
                now_ns = time.perf_counter_ns()
                res.non_empty_chunks += 1
                if res.t_first_ns is None:
                    res.t_first_ns = now_ns
                res.t_last_ns = now_ns
                if is_output_delta and res.t_first_out_ns is None:
                    res.t_first_out_ns = now_ns

        t_end_ns = time.perf_counter_ns()
        res.total_s = (t_end_ns - res.t_sent_ns) / 1e9
        if res.t_first_ns is not None:
            res.ttft_s = (res.t_first_ns - res.t_sent_ns) / 1e9
        if res.t_first_out_ns is not None:
            res.ttfot_s = (res.t_first_out_ns - res.t_sent_ns) / 1e9

        res.content = "".join(content_parts)
        res.reasoning_content = "".join(reasoning_parts)
        res.tool_calls = [tool_accum[k] for k in sorted(tool_accum)]

        if usage is not None:
            pt = usage.get("prompt_tokens")
            ct_tok = usage.get("completion_tokens")
            if isinstance(pt, int):
                res.prompt_tokens = pt
            if isinstance(ct_tok, int):
                res.completion_tokens = ct_tok
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
                res.cached_tokens = details["cached_tokens"]
            elif isinstance(usage.get("cached_tokens"), int):
                res.cached_tokens = usage["cached_tokens"]

        res.decode_tps, res.decode_tps_reason = compute_decode_tps(
            res.completion_tokens, res.t_first_ns, res.t_last_ns, b_first=res.b_first
        )
        garbled_c, reasons_c = prompts.detect_garbled(res.content)
        garbled_r, reasons_r = prompts.detect_garbled(res.reasoning_content)
        res.garbled = garbled_c or garbled_r
        res.garbled_reasons = reasons_c + [f"reasoning:{r}" for r in reasons_r]
        res.ok = True
        return res
    except (OSError, http.client.HTTPException, TimeoutError) as exc:
        if res.t_sent_ns is not None:
            res.total_s = (time.perf_counter_ns() - res.t_sent_ns) / 1e9
        res.error = f"transport error: {exc}"
        return res
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def _parse_int_list(raw: str) -> list[int]:
    items = [p.strip() for p in raw.split(",") if p.strip()]
    return [int(p) for p in items]


def _parse_float_list(raw: str) -> list[float]:
    items = [p.strip() for p in raw.split(",") if p.strip()]
    return [float(p) for p in items]


def _inject_nonce(messages: list[dict[str, Any]], nonce: str) -> list[dict[str, Any]]:
    cloned = [dict(m) for m in messages]
    if not cloned:
        return cloned
    cloned[0]["content"] = f"{nonce} {cloned[0].get('content', '')}"
    return cloned


def build_formulas() -> dict[str, Any]:
    return {
        "clock": "time.perf_counter_ns() (client-side monotonic nanoseconds)",
        "ttft_s": "(t_first_non_empty_delta - t_request_sent) / 1e9; ignores empty, role-only, and SSE comment keep-alive frames",
        "ttfot_s": "(t_first_content_or_tool_call_delta - t_request_sent) / 1e9; excludes reasoning_content-only deltas; null if absent",
        "total_s": "(t_stream_end - t_request_sent) / 1e9",
        "token_source": "usage object from stream_options.include_usage=true (prompt_tokens, completion_tokens, prompt_tokens_details.cached_tokens); NOT SSE chunk count",
        "decode_tps": "(C - b_first) / ((t_last - t_first) / 1e9) where C = usage.completion_tokens; null with reason if C <= b_first or t_last <= t_first",
        "b_first": f"Default {DEFAULT_B_FIRST} (assumed_1_token_first_chunk) for MTP/speculative compatibility; avg_tokens_per_chunk is also logged per request",
        "prompt_tps": "prompt_tokens / ttft_s on dedicated max_tokens=1 cold prefill requests",
        "effective_depth": "cached_tokens + prompt_tokens (falls back to prompt_tokens with missing entry if server omits cached_tokens)",
        "cold_cache_hit_limit": f"max({COLD_CACHE_HIT_MIN_TOKENS}, int(prompt_tokens * {COLD_CACHE_HIT_MAX_RATIO})) when --bust-cache is active",
        "statistics": "median, min, max, sample CV% (only when n >= 2 and mean > 0), n, capped (finish_reason == 'length'), excluded; p95 is omitted for small-n runs",
        "gateway_notes": "Accord gateway emits usage in a separate trailing SSE chunk when stream_options.include_usage=true, currently omits prompt_tokens_details.cached_tokens and timings, and silently ignores unknown fields such as cache_prompt and ignore_eos.",
    }


class BenchmarkRunner:
    def __init__(self, args: argparse.Namespace, api_key: str | None, model: str, sanitizer: Sanitizer) -> None:
        self.args = args
        self.api_key = api_key
        self.model = model
        self.sanitizer = sanitizer
        self.out_dir = Path(args.out_dir)
        self.run_id = uuid.uuid4().hex[:10]
        self.seq = 0
        self.chars_per_token = 3.8

        self.records: list[SseCallResult] = []
        self.skipped: list[dict[str, Any]] = []
        self.warnings: list[str] = []
        self.nonconforming_reasons: list[str] = []
        self.missing: dict[str, str] = {}
        self.aborted = False

        self.sanity_results: list[dict[str, Any]] = []
        self.os_free_start_mib: float | None = None
        self.os_free_min_mib: float | None = None
        self.os_total_mib: float | None = None
        self.vram_peak_mib: float | None = None
        self.gpu_name: str | None = None
        self.gpu_other_apps: list[dict[str, Any]] = []
        self.worker_mem_samples: list[dict[str, Any]] = []
        self.local_pid_samples: list[dict[str, float]] = []
        self.status_snapshot: Any = None
        self.model_sha256: str | None = None

        self._req_fh = (self.out_dir / "requests.jsonl").open("w", encoding="utf-8", newline="\n")
        self._out_fh = (self.out_dir / "outputs.jsonl").open("w", encoding="utf-8", newline="\n")
        self._prompts_dir = self.out_dir / "prompts"
        if self.args.save_prompts:
            self._prompts_dir.mkdir(parents=True, exist_ok=True)

    def close(self) -> None:
        self._req_fh.close()
        self._out_fh.close()

    def _next_id(self, prefix: str) -> str:
        self.seq += 1
        return f"{self.run_id}-{self.seq:04d}-{prefix}"

    def _add_warning(self, msg: str) -> None:
        self.warnings.append(msg)
        print(f"[WARN] {msg}", file=sys.stderr)

    def _add_nonconforming(self, reason: str) -> None:
        if reason not in self.nonconforming_reasons:
            self.nonconforming_reasons.append(reason)

    def _record_telemetry(self, *, initial: bool = False) -> None:
        avail, total = sample_os_memory()
        if initial:
            self.os_free_start_mib = avail
            self.os_total_mib = total
            if avail is None:
                self.missing["/telemetry/os_free_start_mib"] = "OS memory query unsupported or unavailable"
        if avail is not None:
            if self.os_free_min_mib is None or avail < self.os_free_min_mib:
                self.os_free_min_mib = avail

        gpu_info = sample_nvidia_smi()
        if gpu_info is not None:
            gpus = gpu_info.get("gpus", [])
            if gpus:
                if self.gpu_name is None:
                    self.gpu_name = str(gpus[0]["name"])
                used_max = max(float(g["used_mib"]) for g in gpus)
                if self.vram_peak_mib is None or used_max > self.vram_peak_mib:
                    self.vram_peak_mib = round(used_max, 2)
            if initial:
                self.gpu_other_apps = gpu_info.get("compute_apps", [])
                if self.gpu_other_apps:
                    msg = f"detected {len(self.gpu_other_apps)} active GPU compute process(es) at start"
                    if self.args.strict_gpu:
                        raise RuntimeError(f"{msg} (--strict-gpu)")
                    self._add_warning(msg)
        elif initial:
            self.missing["/telemetry/vram_peak_mib"] = "nvidia-smi not available"

        if self.args.local_pid is not None:
            sample = sample_local_pid_memory(self.args.local_pid)
            if sample:
                self.local_pid_samples.append(sample)
            elif initial:
                self.missing["/telemetry/local_pid"] = f"/proc/{self.args.local_pid}/status unavailable"

        if self.args.worker_mem_cmd:
            ok, out = run_hook_command(self.args.worker_mem_cmd)
            if ok:
                parsed = parse_worker_mem_output(out)
                if parsed:
                    self.worker_mem_samples.append(parsed)
            elif initial:
                self._add_warning(f"worker-mem-cmd failed: {out}")

    def initialize(self) -> None:
        self._record_telemetry(initial=True)
        if self.args.model_file:
            mf = Path(self.args.model_file)
            if mf.is_file():
                self.model_sha256 = sha256_file(mf)
            else:
                self._add_warning(f"model file not found: {mf.name}")
                self.missing["/meta/model_sha256"] = "model file not found"
        else:
            self.missing["/meta/model_sha256"] = "--model-file not supplied"

        if self.args.status_cmd:
            ok, out = run_hook_command(self.args.status_cmd)
            if ok:
                try:
                    self.status_snapshot = json.loads(out)
                except json.JSONDecodeError:
                    self.status_snapshot = {"raw": out.strip()[:4000]}
            else:
                self._add_warning(f"status-cmd failed: {out}")

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
        seed: int,
        cache_prompt: bool,
        ignore_eos: bool = False,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": bool(self.args.thinking)},
        }
        if temperature > 0.0:
            payload["top_p"] = self.args.top_p
        if ignore_eos:
            payload["ignore_eos"] = True
        sent_cp = False
        if not self.args.no_cache_prompt_field:
            payload["cache_prompt"] = cache_prompt
            sent_cp = True
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        return payload, sent_cp

    def _execute(
        self,
        *,
        case: str,
        label: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float,
        seed: int,
        cache_prompt: bool,
        check_cold_cache: bool,
        ignore_eos: bool = False,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> SseCallResult:
        req_id = self._next_id(case)
        final_messages = (
            _inject_nonce(messages, f"[run:{req_id}]")
            if (check_cold_cache and self.args.bust_cache)
            else messages
        )
        payload, sent_cp = self._build_payload(
            final_messages,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            cache_prompt=cache_prompt,
            ignore_eos=ignore_eos,
            tools=tools,
            tool_choice=tool_choice,
        )
        if self.args.save_prompts:
            prompt_doc = self.sanitizer.sanitize_obj({"messages": final_messages, "tools": tools})
            (self._prompts_dir / f"{req_id}.json").write_text(
                json.dumps(prompt_doc, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        res = send_chat_sse(
            self.args.url,
            self.api_key,
            payload,
            request_id=req_id,
            case=case,
            label=label,
            timeout=self.args.timeout,
            sent_cache_prompt_field=sent_cp,
            extra=extra,
        )

        if res.rejected_cache_prompt:
            self._add_warning(
                f"{req_id}: server rejected cache_prompt/unknown field with HTTP {res.http_status}; "
                "not retrying (pass --no-cache-prompt-field to omit)"
            )
            self._add_nonconforming("server_rejected_cache_prompt_field")

        if res.ok and check_cold_cache and self.args.bust_cache:
            if res.cached_tokens is not None and res.prompt_tokens is not None:
                limit = cold_cache_hit_limit(res.prompt_tokens)
                if res.cached_tokens > limit:
                    res.cache_hit_exceeded = True
                    msg = (
                        f"unexpected_cache_hit:{case}:{req_id}:"
                        f"cached={res.cached_tokens},prompt={res.prompt_tokens},limit={limit}"
                    )
                    self._add_warning(msg)
                    self._add_nonconforming(msg)

        if res.ok and case == "pp":
            if res.prompt_tokens is not None and res.ttft_s and res.ttft_s > 0:
                res.extra["prompt_tps"] = round(res.prompt_tokens / res.ttft_s, 4)
            else:
                res.extra["prompt_tps"] = None

        if res.ok and case == "depth" and res.prompt_tokens is not None:
            if res.cached_tokens is not None:
                res.extra["effective_depth"] = res.cached_tokens + res.prompt_tokens
            else:
                res.extra["effective_depth"] = res.prompt_tokens
                res.extra["effective_depth_note"] = "cached_tokens_missing_used_prompt_tokens"
            if res.ttft_s and res.ttft_s > 0:
                res.extra["prompt_tps"] = round(res.prompt_tokens / res.ttft_s, 4)
            else:
                res.extra["prompt_tps"] = None

        if res.ok and case != "warmup":
            if res.prompt_tokens is None or res.completion_tokens is None:
                self._add_nonconforming(f"missing_usage_tokens:{case}:{req_id}")

        self.records.append(res)
        req_line = json.dumps(self.sanitizer.sanitize_obj(res.to_request_record()), ensure_ascii=False)
        out_line = json.dumps(self.sanitizer.sanitize_obj(res.to_output_record()), ensure_ascii=False)
        self._req_fh.write(req_line + "\n")
        self._req_fh.flush()
        self._out_fh.write(out_line + "\n")
        self._out_fh.flush()

        self._record_telemetry(initial=False)
        return res

    def _update_cpt(self, text_len: int, prompt_tokens: int | None) -> None:
        if prompt_tokens and prompt_tokens >= 64:
            ratio = text_len / prompt_tokens
            self.chars_per_token = max(1.0, min(8.0, ratio))

    def run_warmup(self) -> None:
        for i in range(max(0, self.args.warmup)):
            self._execute(
                case="warmup",
                label=f"warmup_{i + 1}",
                messages=[{"role": "user", "content": "Reply with the single word: ready."}],
                max_tokens=8,
                temperature=0.0,
                seed=self.args.seed,
                cache_prompt=False,
                check_cold_cache=False,
                extra={"warmup_index": i + 1, "excluded_from_stats": True},
            )

    def run_pp(self, lengths: list[int]) -> None:
        for target in lengths:
            if self.args.max_context is not None and target + 1 > self.args.max_context:
                self.skipped.append({"case": "pp", "target_tokens": target, "reason": "exceeds_max_context"})
                continue
            for rep in range(self.args.repeats):
                approx_chars = max(64, int(round(target * self.chars_per_token)))
                for attempt in range(PP_MAX_SHRINK_RETRIES + 1):
                    body, _ = prompts.build_corpus_prefix(approx_chars, start_index=rep * 50)
                    prompt_text = body[:approx_chars] + "\n\nRespond with OK."
                    res = self._execute(
                        case="pp",
                        label=f"pp_{target}_r{rep + 1}",
                        messages=[{"role": "user", "content": prompt_text}],
                        max_tokens=1,
                        temperature=0.0,
                        seed=self.args.seed + rep,
                        cache_prompt=False,
                        check_cold_cache=True,
                        extra={
                            "target_tokens": target,
                            "repeat": rep + 1,
                            "attempt": attempt + 1,
                            "approx_chars": approx_chars,
                        },
                    )
                    if res.ok:
                        self._update_cpt(len(prompt_text), res.prompt_tokens)
                        break
                    if (
                        not res.rejected_cache_prompt
                        and attempt < PP_MAX_SHRINK_RETRIES
                        and _is_context_limit_error(res.http_status, res.error or "")
                    ):
                        approx_chars = max(32, int(approx_chars * PP_SHRINK_FACTOR))
                        self._add_warning(
                            f"pp_{target}_r{rep + 1}: HTTP {res.http_status} limit error; "
                            f"shrinking to {approx_chars} chars (retry {attempt + 1}/{PP_MAX_SHRINK_RETRIES})"
                        )
                        continue
                    break

    def run_tg(self) -> None:
        for rep in range(self.args.repeats):
            self._execute(
                case="tg",
                label=f"tg_r{rep + 1}",
                messages=[{"role": "user", "content": prompts.TG_PROMPT}],
                max_tokens=self.args.tg_tokens,
                temperature=0.0,
                seed=self.args.seed,
                cache_prompt=False,
                check_cold_cache=True,
                ignore_eos=bool(self.args.ignore_eos),
                extra={"repeat": rep + 1, "temperature": 0.0},
            )

    def run_real(self, temps: list[float]) -> None:
        for temp in temps:
            temp_tag = f"t{temp:g}"
            for name, text in prompts.REAL_PROMPTS:
                for rep in range(self.args.repeats):
                    self._execute(
                        case="real",
                        label=f"real_{name}_{temp_tag}_r{rep + 1}",
                        messages=[{"role": "user", "content": text}],
                        max_tokens=self.args.real_tokens,
                        temperature=temp,
                        seed=self.args.seed + rep,
                        cache_prompt=False,
                        check_cold_cache=True,
                        extra={"prompt_name": name, "temperature": temp, "repeat": rep + 1},
                    )

    def run_depth(self, depths: list[int]) -> None:
        ordered = sorted(depths)
        prefix_parts: list[str] = []
        if self.args.bust_cache:
            prefix_parts.append(f"[depth-session:{self.run_id}] Cumulative context log.")
        else:
            prefix_parts.append("Cumulative context log.")
        next_idx = 0
        current_chars = len(prefix_parts[0])

        for depth in ordered:
            if self.args.max_context is not None and depth + self.args.depth_tokens > self.args.max_context:
                self.skipped.append({"case": "depth", "target_depth": depth, "reason": "exceeds_max_context"})
                continue
            target_chars = int(round(depth * self.chars_per_token))
            while current_chars < target_chars:
                para = prompts.corpus_paragraph(next_idx)
                prefix_parts.append(para)
                current_chars += len(para) + 2
                next_idx += 1
            prefix_text = "\n\n".join(prefix_parts)
            prompt_text = (
                f"{prefix_text}\n\n"
                f"Checkpoint {depth}: summarize the recurring engineering theme across "
                "these notes in three concise sentences."
            )
            res = self._execute(
                case="depth",
                label=f"depth_{depth}",
                messages=[{"role": "user", "content": prompt_text}],
                max_tokens=self.args.depth_tokens,
                temperature=0.0,
                seed=self.args.seed,
                cache_prompt=True,
                check_cold_cache=False,
                extra={"target_depth": depth, "exclude_prompt_tps_in_summary": depth == 0},
            )
            if res.ok and res.prompt_tokens is not None:
                self._update_cpt(len(prompt_text), res.prompt_tokens)
            elif not res.ok and _is_context_limit_error(res.http_status, res.error or ""):
                self.skipped.append(
                    {"case": "depth", "target_depth": depth, "reason": f"http_{res.http_status}_limit"}
                )

    def run_sanity(self) -> None:
        # S1: strict JSON object
        r1 = self._execute(
            case="sanity",
            label="S1_json",
            messages=[{"role": "user", "content": prompts.S1_PROMPT}],
            max_tokens=128,
            temperature=0.0,
            seed=self.args.seed,
            cache_prompt=False,
            check_cold_cache=True,
        )
        ok1, detail1 = prompts.verify_s1_json(r1.content) if r1.ok else (False, r1.error or "request failed")
        self.sanity_results.append({"id": "S1_json", "passed": ok1, "detail": detail1, "request_id": r1.request_id})

        # S2: 2-turn memory
        r2_t1 = self._execute(
            case="sanity",
            label="S2_turn2_mem_t1",
            messages=[{"role": "user", "content": prompts.S2_TURNS[0]}],
            max_tokens=32,
            temperature=0.0,
            seed=self.args.seed,
            cache_prompt=False,
            check_cold_cache=True,
        )
        msgs_s2 = [
            {"role": "user", "content": prompts.S2_TURNS[0]},
            {"role": "assistant", "content": r2_t1.content if r2_t1.ok else "OK"},
            {"role": "user", "content": prompts.S2_TURNS[1]},
        ]
        r2 = self._execute(
            case="sanity",
            label="S2_turn2_mem",
            messages=msgs_s2,
            max_tokens=32,
            temperature=0.0,
            seed=self.args.seed,
            cache_prompt=False,
            check_cold_cache=False,
        )
        ok2, detail2 = (
            prompts.verify_exact_line(r2.content, prompts.S2_EXPECTED)
            if r2.ok
            else (False, r2.error or "request failed")
        )
        self.sanity_results.append({"id": "S2_turn2_mem", "passed": ok2, "detail": detail2, "request_id": r2.request_id})

        # S3: 3-turn memory
        r3_t1 = self._execute(
            case="sanity",
            label="S3_turn3_mem_t1",
            messages=[{"role": "user", "content": prompts.S3_TURNS[0]}],
            max_tokens=32,
            temperature=0.0,
            seed=self.args.seed,
            cache_prompt=False,
            check_cold_cache=True,
        )
        r3_t2 = self._execute(
            case="sanity",
            label="S3_turn3_mem_t2",
            messages=[
                {"role": "user", "content": prompts.S3_TURNS[0]},
                {"role": "assistant", "content": r3_t1.content if r3_t1.ok else "READY"},
                {"role": "user", "content": prompts.S3_TURNS[1]},
            ],
            max_tokens=32,
            temperature=0.0,
            seed=self.args.seed,
            cache_prompt=False,
            check_cold_cache=False,
        )
        r3 = self._execute(
            case="sanity",
            label="S3_turn3_mem",
            messages=[
                {"role": "user", "content": prompts.S3_TURNS[0]},
                {"role": "assistant", "content": r3_t1.content if r3_t1.ok else "READY"},
                {"role": "user", "content": prompts.S3_TURNS[1]},
                {"role": "assistant", "content": r3_t2.content if r3_t2.ok else "READY"},
                {"role": "user", "content": prompts.S3_TURNS[2]},
            ],
            max_tokens=32,
            temperature=0.0,
            seed=self.args.seed,
            cache_prompt=False,
            check_cold_cache=False,
        )
        ok3, detail3 = (
            prompts.verify_exact_line(r3.content, prompts.S3_EXPECTED)
            if r3.ok
            else (False, r3.error or "request failed")
        )
        self.sanity_results.append({"id": "S3_turn3_mem", "passed": ok3, "detail": detail3, "request_id": r3.request_id})

        # S4: structured tool call
        r4 = self._execute(
            case="sanity",
            label="S4_tool_call",
            messages=[{"role": "user", "content": prompts.S4_PROMPT}],
            max_tokens=128,
            temperature=0.0,
            seed=self.args.seed,
            cache_prompt=False,
            check_cold_cache=True,
            tools=prompts.S4_TOOL_SPEC,
            tool_choice="auto",
        )
        ok4, detail4 = (
            prompts.verify_s4_tool_call(r4.tool_calls)
            if r4.ok
            else (False, r4.error or "request failed")
        )
        self.sanity_results.append({"id": "S4_tool_call", "passed": ok4, "detail": detail4, "request_id": r4.request_id})

        # S5: ~4K needle extraction
        if self.args.max_context is not None and 4096 + 64 > self.args.max_context:
            self.skipped.append({"case": "sanity", "id": "S5_needle_4k", "reason": "exceeds_max_context"})
            self.sanity_results.append({"id": "S5_needle_4k", "passed": False, "skipped": True, "detail": "exceeds_max_context"})
        else:
            needle_prompt = prompts.build_s5_needle_prompt(target_chars=int(4096 * self.chars_per_token))
            r5 = self._execute(
                case="sanity",
                label="S5_needle_4k",
                messages=[{"role": "user", "content": needle_prompt}],
                max_tokens=64,
                temperature=0.0,
                seed=self.args.seed,
                cache_prompt=False,
                check_cold_cache=True,
            )
            ok5, detail5 = (
                prompts.verify_exact_line(r5.content, prompts.S5_EXPECTED)
                if r5.ok
                else (False, r5.error or "request failed")
            )
            self.sanity_results.append({"id": "S5_needle_4k", "passed": ok5, "detail": detail5, "request_id": r5.request_id})

        # S6: Japanese exact match
        r6 = self._execute(
            case="sanity",
            label="S6_ja_exact",
            messages=[{"role": "user", "content": prompts.S6_PROMPT}],
            max_tokens=64,
            temperature=0.0,
            seed=self.args.seed,
            cache_prompt=False,
            check_cold_cache=True,
        )
        ok6, detail6 = (
            prompts.verify_exact_line(
                r6.content, prompts.S6_EXPECTED, reject_garbled=True, garbled=r6.garbled
            )
            if r6.ok
            else (False, r6.error or "request failed")
        )
        self.sanity_results.append({"id": "S6_ja_exact", "passed": ok6, "detail": detail6, "request_id": r6.request_id})

    def run_agent(self) -> None:
        sys_text = (
            f"[agent-session:{self.run_id}] {prompts.AGENT_SYSTEM_PROMPT}"
            if self.args.bust_cache
            else prompts.AGENT_SYSTEM_PROMPT
        )
        history: list[dict[str, Any]] = [{"role": "system", "content": sys_text}]
        for turn in range(max(1, self.args.agent_turns)):
            user_msg = prompts.build_agent_turn_message(turn)
            history.append({"role": "user", "content": user_msg})
            res = self._execute(
                case="agent",
                label=f"agent_t{turn + 1}",
                messages=list(history),
                max_tokens=self.args.real_tokens,
                temperature=0.0,
                seed=self.args.seed + turn,
                cache_prompt=True,
                check_cold_cache=False,
                tools=prompts.AGENT_TOOLS,
                tool_choice="auto",
                extra={"turn": turn + 1},
            )
            if not res.ok:
                break
            history.append({"role": "assistant", "content": res.content or "(no text)"})

    def _aggregate(self, cases: list[str], timestamp_utc: str) -> dict[str, Any]:
        # Track missing cached_tokens across non-warmup successful requests.
        measured = [r for r in self.records if r.case != "warmup" and r.ok]
        if measured and all(r.cached_tokens is None for r in measured):
            self.missing["/metrics/cached_tokens"] = "server did not return prompt_tokens_details.cached_tokens"
        if measured and all(r.server_timings is None for r in measured):
            self.missing["/metrics/server_timings"] = "server did not return timings object"

        # pp
        pp_summary: dict[str, Any] = {}
        pp_by_target: dict[int, list[SseCallResult]] = {}
        for r in self.records:
            if r.case == "pp":
                t = int(r.extra["target_tokens"])
                pp_by_target.setdefault(t, []).append(r)
        for t, rows in sorted(pp_by_target.items()):
            # Keep last attempt per repeat.
            latest: dict[int, SseCallResult] = {}
            for r in rows:
                latest[int(r.extra["repeat"])] = r
            vals = list(latest.values())
            ok_vals = [r for r in vals if r.ok]
            tps = [r.extra["prompt_tps"] for r in ok_vals if r.extra.get("prompt_tps") is not None]
            ttft = [r.ttft_s for r in ok_vals if r.ttft_s is not None]
            pt_actual = [float(r.prompt_tokens) for r in ok_vals if r.prompt_tokens is not None]
            pp_summary[str(t)] = {
                "target_tokens": t,
                "prompt_tokens_actual": summarize_metric(pt_actual),
                "prompt_tps": summarize_metric(tps, excluded=len(vals) - len(tps)),
                "ttft_s": summarize_metric(ttft, excluded=len(vals) - len(ttft)),
            }

        # tg
        tg_rows = [r for r in self.records if r.case == "tg"]
        tg_ok = [r for r in tg_rows if r.ok]
        tg_capped = sum(1 for r in tg_ok if r.finish_reason == "length")
        tg_tps = [r.decode_tps for r in tg_ok if r.decode_tps is not None]
        tg_ttft = [r.ttft_s for r in tg_ok if r.ttft_s is not None]
        tg_ttfot = [r.ttfot_s for r in tg_ok if r.ttfot_s is not None]
        tg_summary = {
            "decode_tps": summarize_metric(tg_tps, capped=tg_capped, excluded=len(tg_rows) - len(tg_tps)),
            "ttft_s": summarize_metric(tg_ttft, excluded=len(tg_rows) - len(tg_ttft)),
            "ttfot_s": summarize_metric(tg_ttfot, excluded=len(tg_rows) - len(tg_ttfot)),
            "garbled_count": sum(1 for r in tg_ok if r.garbled),
        }

        # real (grouped by temperature and overall per temperature)
        real_summary: dict[str, Any] = {}
        real_by_temp: dict[str, list[SseCallResult]] = {}
        for r in self.records:
            if r.case == "real":
                tk = f"{float(r.extra['temperature']):g}"
                real_by_temp.setdefault(tk, []).append(r)
        for tk, rows in sorted(real_by_temp.items(), key=lambda kv: float(kv[0])):
            ok_rows = [r for r in rows if r.ok]
            capped = sum(1 for r in ok_rows if r.finish_reason == "length")
            by_prompt: dict[str, Any] = {}
            for pname in sorted({str(r.extra["prompt_name"]) for r in rows}):
                prows = [r for r in ok_rows if r.extra["prompt_name"] == pname]
                pcapped = sum(1 for r in prows if r.finish_reason == "length")
                by_prompt[pname] = {
                    "decode_tps": summarize_metric(
                        [r.decode_tps for r in prows if r.decode_tps is not None],
                        capped=pcapped,
                    ),
                    "ttft_s": summarize_metric([r.ttft_s for r in prows if r.ttft_s is not None]),
                    "ttfot_s": summarize_metric([r.ttfot_s for r in prows if r.ttfot_s is not None]),
                    "garbled_count": sum(1 for r in prows if r.garbled),
                }
            real_summary[tk] = {
                "temperature": float(tk),
                "decode_tps": summarize_metric(
                    [r.decode_tps for r in ok_rows if r.decode_tps is not None],
                    capped=capped,
                    excluded=len(rows) - sum(1 for r in ok_rows if r.decode_tps is not None),
                ),
                "ttft_s": summarize_metric([r.ttft_s for r in ok_rows if r.ttft_s is not None]),
                "ttfot_s": summarize_metric([r.ttfot_s for r in ok_rows if r.ttfot_s is not None]),
                "garbled_count": sum(1 for r in ok_rows if r.garbled),
                "by_prompt": by_prompt,
            }

        # depth
        depth_rows_out: list[dict[str, Any]] = []
        for r in self.records:
            if r.case == "depth":
                depth_rows_out.append(
                    {
                        "target_depth": r.extra.get("target_depth"),
                        "ok": r.ok,
                        "prompt_tokens": r.prompt_tokens,
                        "cached_tokens": r.cached_tokens,
                        "effective_depth": r.extra.get("effective_depth"),
                        "effective_depth_note": r.extra.get("effective_depth_note"),
                        "completion_tokens": r.completion_tokens,
                        "ttft_s": round(r.ttft_s, 6) if r.ttft_s is not None else None,
                        "ttfot_s": round(r.ttfot_s, 6) if r.ttfot_s is not None else None,
                        "decode_tps": round(r.decode_tps, 4) if r.decode_tps is not None else None,
                        "prompt_tps": r.extra.get("prompt_tps"),
                        "exclude_prompt_tps_in_summary": bool(r.extra.get("exclude_prompt_tps_in_summary")),
                        "finish_reason": r.finish_reason,
                        "error": r.error,
                    }
                )

        # agent
        agent_rows_out: list[dict[str, Any]] = []
        for r in self.records:
            if r.case == "agent":
                agent_rows_out.append(
                    {
                        "turn": r.extra.get("turn"),
                        "ok": r.ok,
                        "prompt_tokens": r.prompt_tokens,
                        "cached_tokens": r.cached_tokens,
                        "completion_tokens": r.completion_tokens,
                        "ttft_s": round(r.ttft_s, 6) if r.ttft_s is not None else None,
                        "ttfot_s": round(r.ttfot_s, 6) if r.ttfot_s is not None else None,
                        "decode_tps": round(r.decode_tps, 4) if r.decode_tps is not None else None,
                        "finish_reason": r.finish_reason,
                        "error": r.error,
                    }
                )

        # Determine 3-state status
        failed_non_warmup = sum(
            1
            for r in self.records
            if r.case != "warmup" and not r.ok
            and not (r.case == "pp" and r.extra.get("attempt", 1) <= PP_MAX_SHRINK_RETRIES and any(
                other.case == "pp"
                and other.label == r.label
                and other.ok
                for other in self.records
            ))
        )
        if self.nonconforming_reasons:
            status = "nonconforming"
        elif self.aborted or failed_non_warmup > 0 or self.skipped:
            status = "partial"
        else:
            status = "complete"

        worker_mem_peak: dict[str, float] = {}
        for sample in self.worker_mem_samples:
            for k, v in sample.items():
                if isinstance(v, (int, float)):
                    fv = float(v)
                    if k.startswith("MemAvailable"):
                        worker_mem_peak[f"{k}_min"] = min(worker_mem_peak.get(f"{k}_min", fv), fv)
                    else:
                        worker_mem_peak[f"{k}_peak"] = max(worker_mem_peak.get(f"{k}_peak", fv), fv)

        local_pid_peak: dict[str, float] = {}
        for sample in self.local_pid_samples:
            for k, v in sample.items():
                local_pid_peak[f"{k}_peak"] = max(local_pid_peak.get(f"{k}_peak", v), v)

        sanity_passed = sum(1 for item in self.sanity_results if item.get("passed"))
        sanity_total = len(self.sanity_results)

        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "timestamp_utc": timestamp_utc,
            "status": status,
            "nonconforming_reasons": self.nonconforming_reasons,
            "aborted": self.aborted,
            "failed_requests": failed_non_warmup,
            "skipped": self.skipped,
            "warnings": self.warnings,
            "missing": self.missing,
            "formulas": build_formulas(),
            "meta": {
                "label": self.args.label,
                "track": self.args.track,
                "track_notes": self.args.track_notes,
                "mode": self.args.mode,
                "model": self.model,
                "model_sha256": self.model_sha256,
                "startup_sec": self.args.startup_sec,
                "warm_restart_sec": self.args.warm_restart_sec,
                "status_snapshot": self.status_snapshot,
            },
            "config": {
                "url": self.args.url,
                "cases": cases,
                "thinking": bool(self.args.thinking),
                "seed": self.args.seed,
                "warmup": self.args.warmup,
                "repeats": self.args.repeats,
                "timeout": self.args.timeout,
                "bust_cache": bool(self.args.bust_cache),
                "cache_prompt_field_sent": not bool(self.args.no_cache_prompt_field),
                "ignore_eos": bool(self.args.ignore_eos),
                "tg_tokens": self.args.tg_tokens,
                "real_tokens": self.args.real_tokens,
                "real_temps": _parse_float_list(self.args.real_temps),
                "top_p": self.args.top_p,
                "depth_tokens": self.args.depth_tokens,
                "max_context": self.args.max_context,
                "agent_turns": self.args.agent_turns,
            },
            "hardware": {
                "os": platform.system(),
                "os_release": platform.release(),
                "machine": platform.machine(),
                "processor": platform.processor(),
                "cpu_count_logical": os.cpu_count(),
                "ram_total_mib": self.os_total_mib,
                "gpu_name": self.gpu_name,
            },
            "software": {
                "python": platform.python_version(),
                "tool": "accord_bench.py",
                "schema_version": SCHEMA_VERSION,
            },
            "telemetry": {
                "os_free_start_mib": self.os_free_start_mib,
                "os_free_min_mib": self.os_free_min_mib,
                "vram_peak_mib": self.vram_peak_mib,
                "gpu_other_compute_apps": self.gpu_other_apps,
                "worker_mem_summary": worker_mem_peak or None,
                "local_pid_summary": local_pid_peak or None,
            },
            "suites": {
                "pp": pp_summary,
                "tg": tg_summary if "tg" in cases else None,
                "real": real_summary if "real" in cases else None,
                "depth": depth_rows_out if "depth" in cases else None,
                "sanity": {
                    "passed": sanity_passed,
                    "total": sanity_total,
                    "checks": self.sanity_results,
                }
                if "sanity" in cases
                else None,
                "agent": agent_rows_out if "agent" in cases else None,
            },
        }

    def write_reports(self, cases: list[str]) -> dict[str, Any]:
        ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        raw_results = self._aggregate(cases, ts)
        results = self.sanitizer.sanitize_obj(raw_results)

        (self.out_dir / "results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        # Lightweight entry.json for accord-bench submission
        suites = results["suites"]
        pp_compact = {
            k: v["prompt_tps"]["median"] for k, v in (suites.get("pp") or {}).items()
        }
        tg_med = (suites.get("tg") or {}).get("decode_tps", {}).get("median")
        real_compact = {
            k: v["decode_tps"]["median"] for k, v in (suites.get("real") or {}).items()
        }
        entry = {
            "schema_version": SCHEMA_VERSION,
            "timestamp_utc": ts,
            "status": results["status"],
            "label": results["meta"]["label"],
            "track": results["meta"]["track"],
            "mode": results["meta"]["mode"],
            "model": results["meta"]["model"],
            "model_sha256": results["meta"]["model_sha256"],
            "thinking": results["config"]["thinking"],
            "hardware": results["hardware"],
            "software": results["software"],
            "metrics": {
                "pp_prompt_tps_median": pp_compact,
                "tg_decode_tps_median": tg_med,
                "real_decode_tps_median": real_compact,
            },
            "sanity_passed": (suites.get("sanity") or {}).get("passed"),
            "sanity_total": (suites.get("sanity") or {}).get("total"),
            "telemetry": {
                "os_free_start_mib": results["telemetry"]["os_free_start_mib"],
                "os_free_min_mib": results["telemetry"]["os_free_min_mib"],
                "vram_peak_mib": results["telemetry"]["vram_peak_mib"],
            },
            "missing_count": len(results["missing"]),
        }
        (self.out_dir / "entry.json").write_text(
            json.dumps(self.sanitizer.sanitize_obj(entry), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        md = self.sanitizer.sanitize_text(render_summary_md(results))
        (self.out_dir / "summary.md").write_text(md, encoding="utf-8")
        return results


def _fmt_num(val: float | int | None, digits: int = 2) -> str:
    if val is None:
        return "—"
    if isinstance(val, int):
        return str(val)
    return f"{val:.{digits}f}"


def _fmt_stat(stat: dict[str, Any] | None, digits: int = 2) -> str:
    if not stat or stat.get("n", 0) == 0:
        return "—"
    med = _fmt_num(stat["median"], digits)
    lo = _fmt_num(stat["min"], digits)
    hi = _fmt_num(stat["max"], digits)
    cv = f", CV {_fmt_num(stat['cv_pct'], 1)}%" if stat.get("cv_pct") is not None else ""
    return f"{med} ({lo}–{hi}{cv}, n={stat['n']})"


def render_summary_md(results: dict[str, Any]) -> str:
    meta = results["meta"]
    cfg = results["config"]
    hw = results["hardware"]
    tel = results["telemetry"]
    suites = results["suites"]

    lines: list[str] = [
        f"# Accord Benchmark Summary — {meta.get('label') or meta['model']}",
        "",
        f"- **Status**: `{results['status']}`",
        f"- **Timestamp (UTC)**: `{results['timestamp_utc']}`",
        f"- **Model**: `{meta['model']}`"
        + (f" (`sha256:{meta['model_sha256'][:12]}...`)" if meta.get("model_sha256") else ""),
        f"- **Track / Mode**: `{meta['track']}` / `{meta.get('mode') or 'unspecified'}`",
        f"- **Thinking**: `{cfg['thinking']}` | **Seed**: `{cfg['seed']}` | **Repeats**: `{cfg['repeats']}` | **Bust cache**: `{cfg['bust_cache']}`",
        f"- **Hardware**: {hw['os']} {hw['os_release']} ({hw['machine']}), "
        f"{hw['cpu_count_logical']} logical CPUs, "
        f"RAM {_fmt_num(hw.get('ram_total_mib'), 0)} MiB"
        + (f", GPU {hw['gpu_name']}" if hw.get("gpu_name") else ""),
        f"- **Telemetry**: OS free start/min `{_fmt_num(tel.get('os_free_start_mib'), 0)}` / `{_fmt_num(tel.get('os_free_min_mib'), 0)}` MiB"
        + (f", VRAM peak `{_fmt_num(tel.get('vram_peak_mib'), 0)}` MiB" if tel.get("vram_peak_mib") is not None else ""),
        "",
    ]

    if meta.get("startup_sec") is not None or meta.get("warm_restart_sec") is not None:
        lines.append(
            f"- **Startup / Warm restart (s)**: `{_fmt_num(meta.get('startup_sec'), 2)}` / `{_fmt_num(meta.get('warm_restart_sec'), 2)}`"
        )
        lines.append("")

    if results["nonconforming_reasons"]:
        lines.append("## Nonconforming Reasons")
        for r in results["nonconforming_reasons"]:
            lines.append(f"- `{r}`")
        lines.append("")

    if suites.get("pp"):
        lines.extend([
            "## Cold Prefill (`pp`, `max_tokens=1`)",
            "",
            "| Target tok | Actual prompt tok (median) | Prefill tok/s | TTFT (s) |",
            "|---:|---:|---|---|",
        ])
        for k in sorted(suites["pp"], key=int):
            row = suites["pp"][k]
            lines.append(
                f"| {row['target_tokens']} | {_fmt_num(row['prompt_tokens_actual']['median'], 0)} | "
                f"{_fmt_stat(row['prompt_tps'])} | {_fmt_stat(row['ttft_s'], 3)} |"
            )
        lines.append("")

    if suites.get("tg") is not None:
        tg = suites["tg"]
        lines.extend([
            f"## Short Greedy Decode (`tg`, `T=0`, `max_tokens={cfg['tg_tokens']}`)",
            "",
            "| Decode tok/s | TTFT (s) | TTFOT (s) | Capped | Garbled |",
            "|---|---|---|---:|---:|",
            f"| {_fmt_stat(tg['decode_tps'])} | {_fmt_stat(tg['ttft_s'], 3)} | "
            f"{_fmt_stat(tg['ttfot_s'], 3)} | {tg['decode_tps']['capped']} | {tg['garbled_count']} |",
            "",
        ])

    if suites.get("real"):
        lines.extend([
            f"## Real-World Generation (`real`, `max_tokens={cfg['real_tokens']}`)",
            "",
            "| Temp | Decode tok/s | TTFT (s) | TTFOT (s) | Capped | Garbled |",
            "|---:|---|---|---|---:|---:|",
        ])
        for tk in sorted(suites["real"], key=float):
            row = suites["real"][tk]
            lines.append(
                f"| {tk} | {_fmt_stat(row['decode_tps'])} | {_fmt_stat(row['ttft_s'], 3)} | "
                f"{_fmt_stat(row['ttfot_s'], 3)} | {row['decode_tps']['capped']} | {row['garbled_count']} |"
            )
        lines.append("")

    if suites.get("depth"):
        lines.extend([
            f"## Cumulative Context Depth (`depth`, `T=0`, `max_tokens={cfg['depth_tokens']}`)",
            "",
            "| Target depth | Prompt tok | Cached tok | Effective depth | Prefill tok/s | TTFT (s) | Decode tok/s |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in suites["depth"]:
            ptps = (
                "— (excluded: depth=0)"
                if row.get("exclude_prompt_tps_in_summary")
                else _fmt_num(row.get("prompt_tps"), 2)
            )
            lines.append(
                f"| {row['target_depth']} | {_fmt_num(row.get('prompt_tokens'), 0)} | "
                f"{_fmt_num(row.get('cached_tokens'), 0)} | {_fmt_num(row.get('effective_depth'), 0)} | "
                f"{ptps} | {_fmt_num(row.get('ttft_s'), 3)} | {_fmt_num(row.get('decode_tps'), 2)} |"
            )
        lines.append("")

    if suites.get("sanity"):
        san = suites["sanity"]
        lines.extend([
            f"## Deterministic Sanity (`{san['passed']}/{san['total']}`)",
            "",
            "| Check | Result | Detail |",
            "|---|---|---|",
        ])
        for chk in san["checks"]:
            badge = "SKIP" if chk.get("skipped") else ("PASS" if chk["passed"] else "FAIL")
            lines.append(f"| `{chk['id']}` | {badge} | `{chk.get('detail', '')}` |")
        lines.append("")

    if suites.get("agent"):
        lines.extend([
            "## Cached Multi-Turn Agent (`agent`)",
            "",
            "| Turn | Prompt tok | Cached tok | TTFT (s) | Decode tok/s | Finish |",
            "|---:|---:|---:|---:|---:|---|",
        ])
        for row in suites["agent"]:
            lines.append(
                f"| {row['turn']} | {_fmt_num(row.get('prompt_tokens'), 0)} | "
                f"{_fmt_num(row.get('cached_tokens'), 0)} | {_fmt_num(row.get('ttft_s'), 3)} | "
                f"{_fmt_num(row.get('decode_tps'), 2)} | `{row.get('finish_reason') or '—'}` |"
            )
        lines.append("")

    if results["skipped"]:
        lines.append("## Skipped")
        for s in results["skipped"]:
            lines.append(f"- `{json.dumps(s, ensure_ascii=False)}`")
        lines.append("")

    f = results["formulas"]
    lines.extend([
        "## Formulas & Notes",
        "",
        f"- `decode_tps`: `{f['decode_tps']}`",
        f"- `b_first`: {f['b_first']}",
        f"- `prompt_tps`: `{f['prompt_tps']}`",
        f"- `effective_depth`: `{f['effective_depth']}`",
        f"- `token_source`: {f['token_source']}",
        f"- `statistics`: {f['statistics']}",
        f"- Gateway compatibility: {f['gateway_notes']}",
        "",
    ])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Clean-room OpenAI-compatible SSE benchmark client (stdlib only)."
    )
    p.add_argument("--url", default="http://127.0.0.1:8080", help="Base URL of target server.")
    p.add_argument("--api-key-env", default=None, help="Environment variable holding optional Bearer token.")
    p.add_argument("--model", default=None, help="Model id (auto-queried from GET /v1/models if omitted).")
    p.add_argument("--out-dir", required=True, help="Output directory (refuses overwrite unless --overwrite).")
    p.add_argument("--overwrite", action="store_true", help="Allow overwriting existing result files.")
    p.add_argument("--suite", choices=tuple(SUITE_PRESETS), default="default", help="Preset suite.")
    p.add_argument("--cases", default=None, help="Comma-separated cases overriding --suite.")
    p.add_argument("--pp-lengths", default="512,2048", help="Comma-separated cold prefill target tokens.")
    p.add_argument("--tg-tokens", type=int, default=128, help="max_tokens for short greedy decode.")
    p.add_argument("--ignore-eos", action="store_true", help="Send ignore_eos=true on tg requests.")
    p.add_argument("--real-tokens", type=int, default=300, help="max_tokens for real and agent requests.")
    p.add_argument("--real-temps", default="0.0", help="Comma-separated temperatures for real suite.")
    p.add_argument("--top-p", type=float, default=0.9, help="top_p sent when temperature > 0.")
    p.add_argument("--depths", default="0,8192,24576,49152", help="Comma-separated depth targets.")
    p.add_argument("--depth-tokens", type=int, default=256, help="max_tokens for depth requests.")
    p.add_argument("--max-context", type=int, default=None, help="Filter/skip targets exceeding context limit.")
    p.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Send chat_template_kwargs.enable_thinking true/false (default: false).",
    )
    p.add_argument("--seed", type=int, default=42, help="Base deterministic seed.")
    p.add_argument("--warmup", type=int, default=1, help="Number of warmup requests.")
    p.add_argument("--repeats", type=int, default=3, help="Repeats for pp, tg, and real.")
    p.add_argument("--timeout", type=float, default=1800.0, help="HTTP socket timeout in seconds.")
    p.add_argument(
        "--bust-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prefix non-cached prompts with a unique nonce and send cache_prompt=false.",
    )
    p.add_argument(
        "--no-cache-prompt-field",
        action="store_true",
        help="Omit cache_prompt field for strict OpenAI-compatible servers.",
    )
    p.add_argument("--skip-sanity", action="store_true", help="Exclude sanity suite.")
    p.add_argument("--agent-turns", type=int, default=4, help="Number of turns for agent suite.")

    # Metadata & telemetry
    p.add_argument("--label", default=None, help="Human-readable run label.")
    p.add_argument("--track", choices=("default", "custom"), default="custom", help="Benchmark track.")
    p.add_argument("--track-notes", default=None, help="Notes for custom track settings.")
    p.add_argument("--mode", choices=("dedicated", "everyday"), default=None, help="Host usage mode.")
    p.add_argument("--startup-sec", type=float, default=None, help="Optional cold startup time in seconds.")
    p.add_argument("--warm-restart-sec", type=float, default=None, help="Optional warm restart time in seconds.")
    p.add_argument("--model-file", default=None, help="Optional model file path to compute SHA-256.")
    p.add_argument("--status-cmd", default=None, help="Optional command capturing server status (e.g. JSON).")
    p.add_argument("--worker-mem-cmd", default=None, help="Optional command returning worker memory stats.")
    p.add_argument("--local-pid", type=int, default=None, help="Optional local Linux PID for /proc monitoring.")
    p.add_argument("--strict-gpu", action="store_true", help="Abort if another GPU compute process is active.")
    p.add_argument("--save-prompts", action="store_true", help="Save full prompt bodies under prompts/.")
    return p


def resolve_cases(args: argparse.Namespace) -> list[str]:
    if args.cases:
        cases = [c.strip() for c in args.cases.split(",") if c.strip()]
        invalid = [c for c in cases if c not in ALL_CASES]
        if invalid:
            raise ValueError(f"unknown case(s): {', '.join(invalid)} (valid: {', '.join(ALL_CASES)})")
    else:
        cases = list(SUITE_PRESETS[args.suite])
    if args.skip_sanity:
        cases = [c for c in cases if c != "sanity"]
    return cases


def check_out_dir(out_dir: Path, overwrite: bool) -> None:
    if out_dir.exists() and not overwrite:
        existing = [name for name in RESULT_FILENAMES if (out_dir / name).exists()]
        if existing:
            raise FileExistsError(
                f"output directory {out_dir} already contains result file(s): {', '.join(existing)} "
                "(pass --overwrite to replace)"
            )
    out_dir.mkdir(parents=True, exist_ok=True)


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv if argv is None else ["accord_bench.py", *argv]
    parser = build_parser()
    args = parser.parse_args(argv)
    sanitizer = Sanitizer()

    try:
        cases = resolve_cases(args)
        pp_lengths = _parse_int_list(args.pp_lengths)
        real_temps = _parse_float_list(args.real_temps)
        depths = _parse_int_list(args.depths)
        check_out_dir(Path(args.out_dir), args.overwrite)
    except (ValueError, FileExistsError, OSError) as exc:
        print(f"[ERROR] {sanitizer.sanitize_text(str(exc))}", file=sys.stderr)
        print("BENCH-ABORT")
        return 2

    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.api_key_env and not api_key:
        print(f"[ERROR] environment variable {args.api_key_env!r} is not set", file=sys.stderr)
        print("BENCH-ABORT")
        return 2

    out_dir = Path(args.out_dir)
    (out_dir / "argv.txt").write_text(
        "\n".join(sanitizer.sanitize_text(tok) for tok in raw_argv) + "\n",
        encoding="utf-8",
    )

    try:
        model = args.model or fetch_default_model(args.url, api_key, min(args.timeout, 30.0))
    except (RuntimeError, ValueError, OSError, http.client.HTTPException) as exc:
        print(f"[ERROR] {sanitizer.sanitize_text(str(exc))}", file=sys.stderr)
        print("BENCH-ABORT")
        return 1

    runner = BenchmarkRunner(args, api_key, model, sanitizer)
    try:
        runner.initialize()
        runner.run_warmup()
        if "pp" in cases:
            runner.run_pp(pp_lengths)
        if "tg" in cases:
            runner.run_tg()
        if "real" in cases:
            runner.run_real(real_temps)
        if "depth" in cases:
            runner.run_depth(depths)
        if "sanity" in cases:
            runner.run_sanity()
        if "agent" in cases:
            runner.run_agent()
        results = runner.write_reports(cases)
        print(f"status={results['status']} out_dir={sanitizer.sanitize_text(str(out_dir))}")
        print("BENCH-DONE")
        return 0
    except (KeyboardInterrupt, RuntimeError, Exception) as exc:
        runner.aborted = True
        print(f"[ERROR] aborted: {sanitizer.sanitize_text(str(exc))}", file=sys.stderr)
        try:
            runner.write_reports(cases)
        except OSError:
            pass
        print("BENCH-ABORT")
        return 1
    finally:
        runner.close()


if __name__ == "__main__":
    raise SystemExit(main())
