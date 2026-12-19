# SPDX-License-Identifier: MIT
"""Unit tests for ``accord_bench.py`` using a local mock HTTP/SSE server."""

from __future__ import annotations

import contextlib
import http.server
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Callable
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import accord_bench as bench  # noqa: E402
import accord_bench_prompts as prompts  # noqa: E402


def _sse_data(obj: dict[str, Any] | str) -> bytes:
    body = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    return f"data: {body}\n\n".encode("utf-8")


class _MockServer:
    """Thread-safe local mock OpenAI-compatible SSE server."""

    def __init__(self, handler_fn: Callable[[dict[str, Any], http.server.BaseHTTPRequestHandler, int], None]) -> None:
        self.handler_fn = handler_fn
        self.received: list[dict[str, Any]] = []
        self.headers_seen: list[dict[str, str]] = []
        self.lock = threading.Lock()
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/v1/models":
                    payload = json.dumps(
                        {"object": "list", "data": [{"id": "mock-model-v1", "object": "model"}]}
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw.decode("utf-8"))
                with parent.lock:
                    idx = len(parent.received)
                    parent.received.append(req)
                    parent.headers_seen.append({k.lower(): v for k, v in self.headers.items()})
                parent.handler_fn(req, self, idx)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "_MockServer":
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5)


def _write_sse_response(
    handler: http.server.BaseHTTPRequestHandler,
    frames: list[tuple[float, bytes]],
) -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.close_connection = True
    for delay, chunk in frames:
        if delay > 0:
            time.sleep(delay)
        handler.wfile.write(chunk)
        handler.wfile.flush()


def _send_json_error(handler: http.server.BaseHTTPRequestHandler, status: int, message: str) -> None:
    body = json.dumps({"error": {"message": message}}).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        code = bench.main(argv)
    return code, out_buf.getvalue(), err_buf.getvalue()


def _smart_mock_handler(req: dict[str, Any], handler: http.server.BaseHTTPRequestHandler, _idx: int) -> None:
    msgs = req.get("messages", [])
    last = msgs[-1]["content"] if msgs else ""
    total_chars = sum(len(m.get("content", "")) for m in msgs)
    pt = max(16, total_chars // 4)
    cached = 0
    if req.get("cache_prompt") is True and ("Checkpoint" in last or "Turn " in last):
        cached = max(0, pt - 64)

    tool_calls_out = None
    if "strict JSON object" in last:
        reply = '{"service":"accord","port":8080,"enabled":true,"tags":["local","bench"]}'
    elif "AMBER-CEDAR-742" in last:
        reply = "OK"
    elif "exact reference label" in last:
        reply = "AMBER-CEDAR-742"
    elif "KESTREL" in last or "4.19" in last:
        reply = "READY"
    elif "separated by a single slash" in last:
        reply = "KESTREL/4.19"
    elif "lookup_node_status" in last:
        reply = ""
        tool_calls_out = [
            {
                "index": 0,
                "id": "call_mock_1",
                "type": "function",
                "function": {"name": "lookup_node_status", "arguments": '{"node_name":"worker-alpha","include_metrics":true}'},
            }
        ]
    elif "batch nine" in last and "QUARTZ-9183-MINT" in last:
        reply = "QUARTZ-9183-MINT"
    elif "分散推論の再現性を確認します" in last:
        reply = "分散推論の再現性を確認します"
    elif "Reply with the single word: ready." in last:
        reply = "ready"
    elif req.get("max_tokens") == 1:
        reply = "O"
    else:
        reply = "A steady benchmark reply with distinct tokens for testing."

    frames: list[tuple[float, bytes]] = [(0.02, b": keep-alive\n")]
    if tool_calls_out is not None:
        # Split arguments across two SSE deltas to verify merging.
        frames.append((
            0.0,
            _sse_data({
                "id": "c1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"tool_calls": [{
                    "index": 0, "id": "call_mock_1", "type": "function",
                    "function": {"name": "lookup_node_status", "arguments": '{"node_name":"worker-alpha",'}
                }]}}],
            }),
        ))
        frames.append((
            0.005,
            _sse_data({
                "id": "c1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"tool_calls": [{
                    "index": 0,
                    "function": {"arguments": '"include_metrics":true}'}
                }]}}],
            }),
        ))
        ct = 8
    elif req.get("max_tokens") == 1:
        frames.append((
            0.0,
            _sse_data({
                "id": "c1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": reply}}],
            }),
        ))
        ct = 1
    else:
        mid = max(1, len(reply) // 2)
        frames.append((
            0.0,
            _sse_data({
                "id": "c1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"role": "assistant"}}],
            }),
        ))
        frames.append((
            0.0,
            _sse_data({
                "id": "c1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": reply[:mid]}}],
            }),
        ))
        frames.append((
            0.02,
            _sse_data({
                "id": "c1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": reply[mid:]}}],
            }),
        ))
        ct = 12

    finish_chunk = _sse_data({
        "id": "c1",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    })
    usage_chunk = _sse_data({
        "id": "c1",
        "object": "chat.completion.chunk",
        "choices": [],
        "usage": {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
            "prompt_tokens_details": {"cached_tokens": cached},
        },
    })
    frames.append((0.0, finish_chunk + usage_chunk + b"data: [DONE]\n\n"))
    _write_sse_response(handler, frames)


class AccordBenchTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(bench, "sample_nvidia_smi", return_value=None)
        self.addCleanup(patcher.stop)
        patcher.start()

    def test_full_suite_mock_server(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run1"
            model_file = Path(tmp) / "dummy.gguf"
            model_file.write_bytes(b"accord-test-weights")

            with _MockServer(_smart_mock_handler) as srv:
                code, stdout, stderr = _run_cli([
                    "--url", srv.url,
                    "--out-dir", str(out_dir),
                    "--suite", "full",
                    "--pp-lengths", "128",
                    "--depths", "0,256",
                    "--real-temps", "0.0,0.7",
                    "--repeats", "2",
                    "--warmup", "1",
                    "--agent-turns", "2",
                    "--tg-tokens", "64",
                    "--real-tokens", "64",
                    "--depth-tokens", "64",
                    "--label", "unit-check",
                    "--model-file", str(model_file),
                ])
                self.assertEqual(code, 0, msg=stderr)
                self.assertIn("BENCH-DONE", stdout.strip().splitlines()[-1])

                for fname in bench.RESULT_FILENAMES:
                    self.assertTrue((out_dir / fname).is_file(), f"missing {fname}")

                results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
                self.assertEqual(results["status"], "complete")
                self.assertEqual(results["meta"]["model"], "mock-model-v1")
                self.assertIsNotNone(results["meta"]["model_sha256"])
                self.assertEqual(results["suites"]["sanity"]["passed"], 6)
                self.assertEqual(results["suites"]["sanity"]["total"], 6)
                self.assertIn("128", results["suites"]["pp"])
                self.assertIn("0", results["suites"]["real"])
                self.assertIn("0.7", results["suites"]["real"])
                self.assertEqual(len(results["suites"]["agent"]), 2)
                self.assertGreater(results["suites"]["agent"][1]["cached_tokens"], 0)

                # Depth=0 keeps prompt_tps in results.json, excluded in summary.md
                depth0 = results["suites"]["depth"][0]
                self.assertEqual(depth0["target_depth"], 0)
                self.assertIsNotNone(depth0["prompt_tps"])
                self.assertTrue(depth0["exclude_prompt_tps_in_summary"])
                summary_md = (out_dir / "summary.md").read_text(encoding="utf-8")
                self.assertIn("excluded: depth=0", summary_md)
                self.assertNotIn("p95:", json.dumps(results["suites"]).lower())

                # Verify effective_depth formula: cached_tokens + prompt_tokens
                depth1 = results["suites"]["depth"][1]
                self.assertEqual(
                    depth1["effective_depth"],
                    depth1["cached_tokens"] + depth1["prompt_tokens"],
                )

                # Verify top_p sent only when temperature > 0
                real_t0 = [r for r in srv.received if r.get("temperature") == 0.0 and "top_p" in r]
                real_t7 = [r for r in srv.received if r.get("temperature") == 0.7]
                self.assertEqual(real_t0, [])
                self.assertTrue(all(r.get("top_p") == 0.9 for r in real_t7))

    def test_sanity_failure_cases(self) -> None:
        self.assertFalse(prompts.verify_s1_json('```json\n{"service":"accord"}\n```')[0])
        self.assertFalse(prompts.verify_s1_json('{"service":"accord","port":true,"enabled":true,"tags":["local","bench"]}')[0])
        self.assertFalse(prompts.verify_s1_json('{"service":"accord","port":8080,"enabled":true,"tags":["local","bench"],"extra":1}')[0])
        self.assertFalse(prompts.verify_exact_line("WRONG", prompts.S2_EXPECTED)[0])
        self.assertFalse(prompts.verify_exact_line(prompts.S6_EXPECTED + "。", prompts.S6_EXPECTED)[0])
        self.assertFalse(prompts.verify_exact_line(prompts.S6_EXPECTED, prompts.S6_EXPECTED, reject_garbled=True, garbled=True)[0])
        self.assertFalse(prompts.verify_s4_tool_call([])[0])
        self.assertFalse(prompts.verify_s4_tool_call([
            {"function": {"name": "lookup_node_status", "arguments": '{"node_name":"worker-alpha","include_metrics":"yes"}'}}
        ])[0])
        self.assertFalse(prompts.verify_s4_tool_call([
            {"function": {"name": "other_tool", "arguments": "{}"}}
        ])[0])

    def test_bust_cache_and_no_cache_prompt_field(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with _MockServer(_smart_mock_handler) as srv:
                code, _, _ = _run_cli([
                    "--url", srv.url,
                    "--model", "m",
                    "--out-dir", str(Path(tmp) / "bust"),
                    "--cases", "tg",
                    "--warmup", "0",
                    "--repeats", "2",
                    "--tg-tokens", "16",
                ])
                self.assertEqual(code, 0)
                self.assertEqual(len(srv.received), 2)
                m0 = srv.received[0]["messages"][0]["content"]
                m1 = srv.received[1]["messages"][0]["content"]
                self.assertTrue(m0.startswith("[run:"))
                self.assertTrue(m1.startswith("[run:"))
                self.assertNotEqual(m0.split()[0], m1.split()[0])
                self.assertIs(srv.received[0]["cache_prompt"], False)

            with _MockServer(_smart_mock_handler) as srv:
                code, _, _ = _run_cli([
                    "--url", srv.url,
                    "--model", "m",
                    "--out-dir", str(Path(tmp) / "nobust"),
                    "--cases", "tg",
                    "--warmup", "0",
                    "--repeats", "1",
                    "--tg-tokens", "16",
                    "--no-bust-cache",
                    "--no-cache-prompt-field",
                ])
                self.assertEqual(code, 0)
                self.assertFalse(srv.received[0]["messages"][0]["content"].startswith("[run:"))
                self.assertNotIn("cache_prompt", srv.received[0])

    def test_cache_prompt_rejection_marks_nonconforming_without_retry(self) -> None:
        def reject_handler(_req: dict[str, Any], handler: http.server.BaseHTTPRequestHandler, _idx: int) -> None:
            _send_json_error(handler, 422, "extra inputs are not permitted: cache_prompt")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "rej"
            with _MockServer(reject_handler) as srv:
                code, stdout, _ = _run_cli([
                    "--url", srv.url,
                    "--model", "m",
                    "--out-dir", str(out_dir),
                    "--cases", "tg",
                    "--warmup", "0",
                    "--repeats", "1",
                ])
                self.assertEqual(code, 0)
                self.assertIn("BENCH-DONE", stdout)
                self.assertEqual(len(srv.received), 1)
                results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
                self.assertEqual(results["status"], "nonconforming")
                self.assertIn("server_rejected_cache_prompt_field", results["nonconforming_reasons"])

    def test_ttft_vs_ttfot_and_ignore_empty_frames(self) -> None:
        def reasoning_handler(_req: dict[str, Any], handler: http.server.BaseHTTPRequestHandler, _idx: int) -> None:
            frames = [
                (0.005, b": ping\n"),
                (0.005, _sse_data({"choices": [{"index": 0, "delta": {"role": "assistant"}}]})),
                (0.005, _sse_data({"choices": [{"index": 0, "delta": {"content": ""}}]})),
                (0.010, _sse_data({"choices": [{"index": 0, "delta": {"reasoning_content": "think"}}]})),
                (0.060, _sse_data({"choices": [{"index": 0, "delta": {"content": "answer"}}]})),
                (0.010, _sse_data({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})),
                (0.0, _sse_data({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 6}})),
                (0.0, b"data: [DONE]\n\n"),
            ]
            _write_sse_response(handler, frames)

        with _MockServer(reasoning_handler) as srv:
            res = bench.send_chat_sse(
                srv.url,
                None,
                {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                request_id="r1",
                case="tg",
                label="r1",
                timeout=10.0,
                sent_cache_prompt_field=False,
            )
            self.assertTrue(res.ok)
            self.assertEqual(res.non_empty_chunks, 2)
            self.assertIsNotNone(res.ttft_s)
            self.assertIsNotNone(res.ttfot_s)
            assert res.ttft_s is not None and res.ttfot_s is not None
            self.assertGreater(res.ttfot_s, res.ttft_s + 0.015)

        def reasoning_only_handler(_req: dict[str, Any], handler: http.server.BaseHTTPRequestHandler, _idx: int) -> None:
            frames = [
                (0.005, _sse_data({"choices": [{"index": 0, "delta": {"reasoning_content": "only"}}]})),
                (0.005, _sse_data({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]})),
                (0.0, _sse_data({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 1}})),
                (0.0, b"data: [DONE]\n\n"),
            ]
            _write_sse_response(handler, frames)

        with _MockServer(reasoning_only_handler) as srv:
            res = bench.send_chat_sse(
                srv.url, None, {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                request_id="r2", case="tg", label="r2", timeout=10.0, sent_cache_prompt_field=False,
            )
            self.assertTrue(res.ok)
            self.assertIsNotNone(res.ttft_s)
            self.assertIsNone(res.ttfot_s)

    def test_b_first_decode_tps_formula(self) -> None:
        tps, reason = bench.compute_decode_tps(11, 100_000_000, 1_100_000_000, b_first=1)
        self.assertIsNone(reason)
        self.assertAlmostEqual(tps or 0.0, 10.0, places=6)

        tps2, reason2 = bench.compute_decode_tps(10, 0, 800_000_000, b_first=2)
        self.assertIsNone(reason2)
        self.assertAlmostEqual(tps2 or 0.0, 10.0, places=6)

        self.assertIsNone(bench.compute_decode_tps(1, 0, 1_000_000_000, b_first=1)[0])
        self.assertIsNone(bench.compute_decode_tps(10, 500, 500, b_first=1)[0])
        self.assertIsNone(bench.compute_decode_tps(None, 0, 1_000_000_000, b_first=1)[0])

    def test_cached_tokens_exceeded_marks_nonconforming(self) -> None:
        def make_handler(cached_val: int):
            def h(_req: dict[str, Any], handler: http.server.BaseHTTPRequestHandler, _idx: int) -> None:
                frames = [
                    (0.005, _sse_data({"choices": [{"index": 0, "delta": {"content": "x"}}]})),
                    (0.0, _sse_data({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]})),
                    (0.0, _sse_data({"choices": [], "usage": {
                        "prompt_tokens": 200, "completion_tokens": 1,
                        "prompt_tokens_details": {"cached_tokens": cached_val},
                    }})),
                    (0.0, b"data: [DONE]\n\n"),
                ]
                _write_sse_response(handler, frames)
            return h

        with tempfile.TemporaryDirectory() as tmp:
            # Tiny BOS-sized hit is permitted
            out_ok = Path(tmp) / "ok"
            with _MockServer(make_handler(4)) as srv:
                _run_cli([
                    "--url", srv.url, "--model", "m", "--out-dir", str(out_ok),
                    "--cases", "pp", "--pp-lengths", "200", "--warmup", "0", "--repeats", "1",
                ])
            self.assertEqual(json.loads((out_ok / "results.json").read_text(encoding="utf-8"))["status"], "complete")

            # Large unexpected hit marks nonconforming
            out_bad = Path(tmp) / "bad"
            with _MockServer(make_handler(150)) as srv:
                _run_cli([
                    "--url", srv.url, "--model", "m", "--out-dir", str(out_bad),
                    "--cases", "pp", "--pp-lengths", "200", "--warmup", "0", "--repeats", "1",
                ])
            res_bad = json.loads((out_bad / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(res_bad["status"], "nonconforming")
            self.assertTrue(any("unexpected_cache_hit" in r for r in res_bad["nonconforming_reasons"]))

    def test_pp_shrink_retry_on_413(self) -> None:
        lengths_seen: list[int] = []

        def shrink_handler(req: dict[str, Any], handler: http.server.BaseHTTPRequestHandler, idx: int) -> None:
            lengths_seen.append(len(req["messages"][0]["content"]))
            if idx == 0:
                _send_json_error(handler, 413, "HTTP request body exceeds max_body_bytes")
                return
            _smart_mock_handler(req, handler, idx)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "shrink"
            with _MockServer(shrink_handler) as srv:
                code, _, _ = _run_cli([
                    "--url", srv.url, "--model", "m", "--out-dir", str(out_dir),
                    "--cases", "pp", "--pp-lengths", "200", "--warmup", "0", "--repeats", "1",
                ])
            self.assertEqual(code, 0)
            self.assertEqual(len(lengths_seen), 2)
            self.assertLess(lengths_seen[1], lengths_seen[0])
            res = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(res["status"], "complete")

    def test_overwrite_refusal_and_allow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "existing"
            out_dir.mkdir()
            (out_dir / "results.json").write_text("{}", encoding="utf-8")

            code, stdout, stderr = _run_cli([
                "--url", "http://127.0.0.1:9",
                "--model", "m",
                "--out-dir", str(out_dir),
                "--cases", "tg",
            ])
            self.assertNotEqual(code, 0)
            self.assertIn("BENCH-ABORT", stdout)
            self.assertIn("overwrite", stderr.lower())

            with _MockServer(_smart_mock_handler) as srv:
                code2, stdout2, _ = _run_cli([
                    "--url", srv.url, "--model", "m", "--out-dir", str(out_dir),
                    "--cases", "tg", "--warmup", "0", "--repeats", "1", "--overwrite",
                ])
            self.assertEqual(code2, 0)
            self.assertIn("BENCH-DONE", stdout2)

    def test_max_context_skips_depth_and_marks_partial(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "partial"
            with _MockServer(_smart_mock_handler) as srv:
                code, _, _ = _run_cli([
                    "--url", srv.url, "--model", "m", "--out-dir", str(out_dir),
                    "--cases", "depth", "--depths", "0,4096", "--depth-tokens", "128",
                    "--max-context", "1024", "--warmup", "0",
                ])
            self.assertEqual(code, 0)
            res = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(res["status"], "partial")
            self.assertEqual(len(res["skipped"]), 1)
            self.assertEqual(res["skipped"][0]["target_depth"], 4096)

    def test_parse_proc_status_and_worker_mem(self) -> None:
        sample = (
            "Name:\tworker\n"
            "VmRSS:\t204800 kB\n"
            "RssAnon:\t153600 kB\n"
            "RssFile:\t51200 kB\n"
            "VmSwap:\t1024 kB\n"
            "MemAvailable:\t8388608 kB\n"
        )
        parsed = bench.parse_proc_status(sample)
        self.assertEqual(parsed["VmRSS_mib"], 200.0)
        self.assertEqual(parsed["RssAnon_mib"], 150.0)
        self.assertEqual(parsed["RssFile_mib"], 50.0)
        self.assertEqual(parsed["VmSwap_mib"], 1.0)
        self.assertEqual(parsed["MemAvailable_mib"], 8192.0)

        json_parsed = bench.parse_worker_mem_output('{"VmRSS_mib": 123.5, "MemAvailable_mib": 4096}')
        self.assertEqual(json_parsed["VmRSS_mib"], 123.5)

    def test_sanitizer_redacts_secrets(self) -> None:
        # Construct sensitive test strings dynamically to satisfy repo hygiene scans.
        ip_10 = ".".join(("10", "0", "0", "9"))
        ip_172 = ".".join(("172", "16", "5", "1"))
        ip_192 = ".".join(("192", "168", "1", "42"))
        ip_ts = ".".join(("100", "64", "12", "3"))
        win_home = "C:" + "\\U" + "sers\\alice\\models\\m.gguf"
        unix_home = "/ho" + "me/alice/secret"
        san = bench.Sanitizer(home_dir="C:" + "\\U" + "sers\\alice", hostname="workstation-xyz")

        raw = (
            f"hosts={ip_10},{ip_172},{ip_192},{ip_ts},127.0.0.1,192.0.2.1 "
            f"p1={win_home} p2={unix_home} host=workstation-xyz "
            "Authorization: Bearer sk-secret-token-12345"
        )
        cleaned = san.sanitize_text(raw)
        for forbidden in (ip_10, ip_172, ip_192, ip_ts, "alice", "workstation-xyz", "sk-secret-token-12345"):
            self.assertNotIn(forbidden, cleaned)
        self.assertIn("127.0.0.1", cleaned)
        self.assertIn("192.0.2.1", cleaned)
        self.assertIn("Bearer <REDACTED>", cleaned)

    def test_garbled_detector(self) -> None:
        self.assertFalse(prompts.detect_garbled("Clean English and 日本語 text.")[0])
        py_divider = "def f():\n    # " + ("-" * 66) + "\n    return 1\n"
        self.assertFalse(prompts.detect_garbled(py_divider)[0])
        self.assertFalse(prompts.detect_garbled("===" * 20)[0])
        self.assertFalse(prompts.detect_garbled("---" * 10)[0])

        self.assertTrue(prompts.detect_garbled("bad \ufffd char")[0])
        self.assertTrue(prompts.detect_garbled("ctrl\x00\x01\x02text")[0])
        self.assertTrue(prompts.detect_garbled("looping-" * 8)[0])
        self.assertTrue(prompts.detect_garbled("0" * 30)[0])
        self.assertTrue(prompts.detect_garbled("a" * 30)[0])
        self.assertTrue(prompts.detect_garbled("ああ" * 20)[0])
        self.assertTrue(prompts.detect_garbled("-" * 150)[0])

    def test_sanity_prompts_avoid_refusal_and_literal_brackets(self) -> None:
        s2_text = "\n".join(prompts.S2_TURNS).lower()
        s3_text = "\n".join(prompts.S3_TURNS)
        self.assertNotIn("passphrase", s2_text)
        self.assertIn("reference label", s2_text)
        self.assertNotIn("<name>/<version>", s3_text)
        self.assertIn("EXAMPLE/1.0", s3_text)

    def test_jsonl_flushed_per_request(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "flush"
            seen_lines_on_second: list[int] = []

            def flush_handler(req: dict[str, Any], handler: http.server.BaseHTTPRequestHandler, idx: int) -> None:
                if idx == 1:
                    req_lines = (out_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines()
                    out_lines = (out_dir / "outputs.jsonl").read_text(encoding="utf-8").splitlines()
                    seen_lines_on_second.append(len(req_lines))
                    seen_lines_on_second.append(len(out_lines))
                _smart_mock_handler(req, handler, idx)

            with _MockServer(flush_handler) as srv:
                code, _, _ = _run_cli([
                    "--url", srv.url, "--model", "m", "--out-dir", str(out_dir),
                    "--cases", "tg", "--warmup", "0", "--repeats", "2", "--tg-tokens", "16",
                ])
            self.assertEqual(code, 0)
            self.assertEqual(seen_lines_on_second, [1, 1])

    def test_sse_error_frame_captured(self) -> None:
        def err_handler(_req: dict[str, Any], handler: http.server.BaseHTTPRequestHandler, _idx: int) -> None:
            frames = [
                (0.0, b'event: error\ndata: {"error":{"message":"backend boom","code":"stream_error"}}\n\n'),
            ]
            _write_sse_response(handler, frames)

        with _MockServer(err_handler) as srv:
            res = bench.send_chat_sse(
                srv.url, None, {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                request_id="re", case="tg", label="re", timeout=10.0, sent_cache_prompt_field=False,
            )
            self.assertFalse(res.ok)
            self.assertIn("backend boom", res.error or "")


if __name__ == "__main__":
    unittest.main()
