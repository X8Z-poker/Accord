---
name: Benchmark / Hardware Report
about: Share verified benchmark results on hardware or topologies not yet measured
title: "[Benchmark]: "
labels: ["benchmark"]
---

> **Tip**: For full `tools/accord_bench.py` results with `entry.json` and a sanitized `cluster.toml`, you can also submit a PR directly to [`X8Z-poker/accord-bench`](https://github.com/X8Z-poker/accord-bench) (human or AI coding agent via `AGENTS.md` / `CLAUDE.md`).

## Cluster Topology & Hardware

- **Parallelism Mode**: (e.g., Stage PP, Expert Fabric EP, Hybrid PP+EP, Single-Node)
- **Islands (OS / GPU / RAM / Engine Plugin / Link)**:
  - Island 0:
  - Island 1:

## Model & Configuration

- **Model & Quantization**:
- **Context Length / KV Cache / Wire Quant**: (e.g., `--ctx 65536`, `--kv q8`, `wire_quant = q8_0`)
- **Command / Flags**:

## `tools/accord_bench.py` Summary

- **`pp` (Prefill tok/s & TTFT)**:
- **`tg` (Greedy decode tok/s & TTFOT)**:
- **`real` (Real-world decode tok/s)**:
- **`depth` (Cumulative context depth)**:
- **`min OS_free` / `RssAnon`**:
- **`file_rd` / `garbled`**:

## Sanitized `cluster.toml`

> **Privacy reminder**: Redact RFC 1918 private IPs (`10.x`, `172.16-31.x`, `192.168.x`), CGNAT/VPN IPs (`100.64-127.x`), hostnames, secrets, and personal home directory paths before pasting.

```toml
# Paste sanitized cluster.toml here
```
