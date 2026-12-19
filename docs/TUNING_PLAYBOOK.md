# Accord `v0.6.0` Tuning Playbook

Accord is not an auto-tuner. It uses explicit configuration and diagnostic output so you can tune a cluster reproducibly. See [GLOSSARY.md](GLOSSARY.md) for term definitions and [AI_SETUP.md](AI_SETUP.md) for OS and networking setup essentials.

---

## 1. Exit Criteria (Define First)

Tuning can go on forever. Stop once all safety requirements pass and either stopping condition is met.

**Safety requirements (mandatory)**
- `garbled = 0` (no corrupted output)
- `VmSwap = 0` (no swap usage on Linux workers)
- `file_rd = 0` (no disk reads during steady-state EP decode)
- `min OS_free >= ram_keep` (enough free RAM left for the OS and other apps)

**Stopping conditions (either one)**
- You reached your target prefill and decode speeds.
- Two or three consecutive single-variable changes moved the result by less than the measured `CV%`.

---

## 2. Measurement and Log Reading

### 2.1 Establishing a Baseline with `tools/accord_bench.py`

For cold runs (no prefix cache), keep `session_cache_ram = "0"` (the default) in `cluster.toml`.

```bash
python tools/accord_bench.py \
  --url http://127.0.0.1:8080 \
  --out-dir ./bench_out \
  --suite default \
  --warmup 1 \
  --repeats 3 \
  --label base
```

- `--suite`: `default` (`pp`, `tg`, `real`, `depth`, `sanity`), `quick` (omits `depth`), or `full` (adds `agent`).
- Files written under `--out-dir`: `summary.md`, `results.json`, `requests.jsonl`, `outputs.jsonl`, `entry.json`, and `argv.txt`.
- Key metrics: `Prefill tok/s`, `TTFT (s)`, `TTFOT (s)`, `Decode tok/s`, `CV%`, `garbled`, `OS free start/min`, and `VRAM peak` (via `nvidia-smi`).
- To include `RssAnon`, `RssFile`, `VmRSS`, and `VmSwap` for a Linux worker, pass `--worker-mem-cmd` (or `--local-pid` for a local PID).
- **Note**: `accord_bench.py` does not emit `file_rd`. Check `file_rd` separately using OS or engine disk-read counters; `file_rd > 0` indicates possible spillover/overflow, though when read from generic OS disk-read counters alone, the exact read target cannot be uniquely identified without confirming.

### 2.2 `accord up --trace` and Remote Logs

Start the cluster in the foreground:

```bash
accord up qwen38 -c cluster.toml --ctx 65536 --kv q8 --vram-reserve 1728 --ram-keep 8192 --trace
```

Run the monitoring commands below in a separate terminal:

```bash
accord ps
accord status -t --json
accord logs --all --role expert --tail 100
accord logs --all --role stage --tail 100
```

> **USB-AOA note**: While a USB-AOA Android island is active, `accord status` and `accord logs` replace the single `CH_AGENT` stream on `accord-usb-bridge` and stop the worker. Use zero-network `accord ps` instead (see [ROADMAP.md](ROADMAP.md)).

With `--trace` (or `ACCORD_TRACE_WINDOW=1`), each verification window prints one line to `stderr`:

```text
[accord-tail-win] nt=8 acc=7/7 rb=0 tot=121.2ms
```

- `nt`: Verification window length (1 seed token plus `nt - 1` draft tokens; `1` without a drafter).
- `acc`: Accepted draft tokens out of `nt - 1`.
- `rb`: Rollback count.
- `tot`: Wall-clock time per window across all stages.

Note: `--trace-stage-log <PATH>` passes a log path hook to the local stage worker, but in `v0.6.0` it is a compatibility no-op (writes no file) in `accord-engine-llamacpp` and `accord-engine-strata`.

### 2.3 Run Log (Change One Variable per Run)

| Run ID | Single Variable Changed | pp512 / pp2048 | Decode Median (CV%) | `[accord-tail-win]` | min OS_free | Peak VRAM | Worker VmRSS / VmSwap | file_rd | garbled | Keep? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `base` | Defaults (unpinned) | | | | | | | | | Keep |
| `r1` | | | | | | | | | | |

---

## 3. RAM / VRAM Knob Reference and Budget Resolution

### 3.1 Where Knobs Live and What They Affect

| Knob | Location | Accepted Syntax | Affects Planner? | Affects Runtime (`ResourceBox`)? |
| :--- | :--- | :--- | :--- | :--- |
| `budget` | Each unit in `cluster.toml` | `"16GiB"`, `"free:65%"`, `"total:85%"`, `"-1728MiB"`, `"0"` | **Yes** | **Yes** |
| `spill` | Each unit in `cluster.toml` | `"0"` only (any non-zero value fails validation) | N/A | Yes (`--spill-budget-bytes 0`) |
| `--vram-reserve <MIB>` | `accord up` CLI | Integer MiB (e.g. `1728`); no `--vram-margin` CLI flag | **Yes** (host only) | **Yes** (host only) |
| `--ram-keep <MIB>` | `accord up` CLI | Integer MiB (e.g. `8192`) | **Yes** (host only) | **Yes** (host only) |
| `--ram-budget <BYTES>` | `accord up` CLI | Integer bytes or size string such as `"16GiB"` | **Yes** (host only) | **Yes** (host only) |
| `[local.tune]` | `local.toml` / `cluster.toml` / `--tune` (hidden CLI flag) | String key-value pairs (11 keys listed below) | **Yes** (memory keys) | **Yes** |
| `--max-ram-gib <GiB>` | `--accord-expert-worker` only | Integer GiB; not in `accord` CLI or TOML | N/A | Standalone EP worker startup |

Planner (`accord-planner`) and runtime worker launch share one unified budget resolver. `--vram-reserve`, `--ram-keep`, `--ram-budget`, and `[local.tune]` affect both `--dry-run` planning and runtime `ResourceBox` emission. Inspect the resolved caps and `binding_source` per pool in `budget_breakdown` inside `accord up --dry-run` JSON output.

### 3.2 Unified Resolution Rules (Stricter Wins Once)

For each pool, Accord evaluates the explicit/percent cap, reserve headroom, and platform guard once against the same raw `free.min(total)` and takes the minimum (no double deduction):

| Combination | Actual Behavior | Double-Deducted? |
| :--- | :--- | :--- |
| `budget = "-1728MiB"` + `--vram-reserve 2048` | CLI `--vram-reserve` replaces budget reserve (`2048 MiB`); `vram_budget_bytes` stays unset | **No** |
| `budget = "12GiB"` (or `"total:85%"`) + `--vram-reserve` | Stricter bound wins once against raw free; both `--vram-budget-bytes` and `--vram-reserve-mib` are emitted to protect live headroom | **No** |
| `sys_ram budget = "-16GiB"` + `--ram-keep` | CLI `--ram-keep` replaces budget reserve; `ram_budget_bytes` stays unset | **No** |
| `sys_ram budget = "free:65%"` (or `"16GiB"`) + `--ram-keep` | Stricter bound wins once against raw free; both `--ram-budget-bytes` and `--ram-keep-mib` are emitted | **No** |
| `--ram-keep` + `--ram-budget` together | Both evaluated once against raw free; stricter cap wins and both flags are emitted | **No** |
| Windows WDDM guard + `budget` (`-16GiB` / `free:65%`) | Computed from raw free memory, then combined with `.min()` | **No** |
| UMA (Apple Silicon, APU, etc.) VRAM + `sys_ram` | Planner takes `max(VRAM cap, sum of sys_ram budgets)` and does **not** add them | **Not double-counted** |

Notes:
- Host precedence: `cluster [local.tune]` < `host local.toml [local.tune]` < `[islands.<host>.tune]` < `CLI --tune` (hidden CLI flag) < `CLI flags`. Host CLI flags and `local.toml` entries do not leak to remote islands.
- Remote precedence: A remote island's own `local.toml [local.tune]` overrides host RPC settings field by field for both Stage PP workers (`ResourceBox`) and EP workers (`threads`/`cpu_cores`, `io_timeout_secs`, and non-zero `ram_budget`/`vram_budget`; `[local].expert_threads` remains a fallback default when the host omits `threads`).
- On Windows hosts with 64 GiB or less of RAM, using `free:XX%` or `total:XX%` for `sys_ram` enforces the WDDM guard's 50% cap minus a `2048 MiB` reserve (e.g., 30 GiB on a 64 GiB single-GPU host). Setting an explicit `"16GiB"` / `"-16GiB"` in `cluster.toml`, or passing `--ram-budget` / `--ram-keep` (or `ram_budget` / `ram_keep_mib` in `[local.tune]`), lifts the 50% cap while keeping the `2048 MiB` reserve.
- Run `accord up --dry-run` to inspect the exact `budget_breakdown` JSON (including `effective_cap_bytes`, `binding_source`, and `emit_budget_bytes` / `emit_reserve_mib`).

### 3.3 Canonical `[local.tune]` Keys (11 Total, All Unset by Default)

`[local.tune]` and `[islands.<id>.tune]` strictly reject unknown keys and legacy engine keys. All 11 keys are wired at runtime. Run `accord doctor` beforehand to catch mistakes.

- `vram_budget`: Size string such as `"12GiB"` (`free:XX%` and `"-1728MiB"` are not allowed).
- `vram_reserve_mib` (alias: `vram_margin_mb`): Integer MiB string (e.g. `"1728"`).
- `ram_budget` (alias: `memory_cap`): Size string such as `"16GiB"` (`free:XX%` and negative values are not allowed).
- `ram_keep_mib`: Integer MiB string.
- `spill_budget`: Size string such as `"0"`.
- `cpu_cores`: Core specification string (e.g. `"6"`, `"0-17"`). Takes precedence over `threads` when both are set.
- `threads`: Positive integer string. Maps to `--cpu-cores <N>` as a fallback when `cpu_cores` is unset (and sets `--threads` on EP workers).
- `max_chunk`: Positive integer string (e.g. `"256"`).
- `max_window`: Positive integer string (see Section 5).
- `io_timeout_secs`: Positive integer string (default `600` for Stage PP; `300` when unset or `0` in `accord-wire-c` `acrd_serve_expert_tcp`). Controls local stages, a remote worker's own `local.toml`, the coordinator timeout (maximum across active stage islands), and EP workers. Setting `[islands.<remote>.tune].io_timeout_secs` on the host does not push the timeout over `StartWorker` to remote Stage PP workers (Accord emits a warning); set it in the remote worker's `local.toml [local.tune]` instead.
- `output_owner`: `"auto"`, `"tail"`, or `"head"`. Precedence: `cluster [local.tune]` < `host local.toml [local.tune]` < `[islands.<host>.tune]` < `CLI --tune` < `CLI --output-owner`.

---

## 4. Choosing PP vs. EP (Unified Decision Table)

| Model and Link | Recommended Mode | Why |
| :--- | :--- | :--- |
| Dense model (any size) | **Stage PP** | No experts, so EP does not apply. |
| 35B-class MoE (slightly larger than one GPU) | **Stage PP** | Layer splitting is simple and avoids per-layer EP traffic over 1GbE. |
| Large MoE (e.g. 125B-class) + low-latency wired link (1GbE LAN, USB AOA, USB CDC-NCM) | **Expert Fabric EP** | Keeps shared layers and hot experts on the main GPU while placing cold experts in remote RAM. |
| Large MoE (e.g. 125B-class) + high-latency link (Wi-Fi, WAN, long-haul VPN) | **Stage PP** | Only 1 RTT per stage boundary per verification window. |
| Mixing arbitrary engines layer-by-layer (e.g. `Strata` + `llamacpp`) | **Stage PP** | Each stage runs as an independent process across contiguous layers (`EP` also supports mixing a different Host engine such as `Strata` with `llamacpp` EP workers). |

---

## 5. Tuning Stage PP

### 5.1 Finding the Layer Split `K`

1. **Inspect the default split**: Run `--dry-run` without pinned layers to check the architecture-aware KV estimate and automatic split:
   ```bash
   accord up qwen38 -c cluster.toml --ctx 32768 --kv q8 --dry-run
   ```
   *(`--dry-run` is strictly offline with no network probes; it honors `--ctx`, `--kv`, `--vram-reserve`, `--ram-keep`, `--ram-budget`, `[local.tune]`, `--output-owner`, `--drafter`, `--no-draft`, `--stage-layers`, `--max-chunk`, and island selection (`--local` / `--only` / `--exclude`). It always emits `budget_breakdown` for the host island; multi-island configs and `--stage-layers` runs return `stages: null` (`mode: "manual_pinned_offline"` when pinned), and `--output-owner auto` stays `"auto"` in offline output until live stage topology is probed.)*
   For a rough offline estimate, run `accord model plan -m /path/to/model.gguf -c cluster.toml --kv-per-layer 16MiB`. To inspect per-layer weight sizes, run `accord model inspect /path/to/model.gguf --json`. (`model plan` does not accept `--ctx` or `--kv`.)
2. **Pack the fastest device first**: Because PP decode runs stages sequentially, place as many contiguous layers as fit inside `VRAM - vram_reserve - KV` on Stage 0 (the fastest GPU).
3. **Search with `±2`, then `±1`**: Move `K` by 2 layers at a time from the initial split and measure with `accord_bench.py`. Once you find the peak, refine by 1 layer at a time. Stop when the difference falls below `CV%`. Pin the final range with `layers = "0..32"` in `cluster.toml` (or `--stage-layers island.compute=0..32` on the CLI).

### 5.2 `HeadOutput` vs. `TailOutput` (`--output-owner`)

- **`auto` (default)**: Selects `head` when there are 2 or more stages, Stage 0 runs on the host with `head_output: true`, and the final stage is remote. Otherwise selects `tail`.
- **`head` (`HeadOutput`)**: Keeps the output head, sampling, and drafter on Stage 0 on the host; downstream stages run only transformer layers. Use this when the main GPU is Stage 0 and downstream nodes are slower CPUs or mobile devices.
- **`tail` (`TailOutput`)**: Places `output.weight` and sampling on the final stage. Use this when the final stage holds the fastest GPU.

### 5.3 Example: Heterogeneous 2-Host PP (`Strata` CUDA + `llamacpp` CPU)

```toml
[cluster]
host       = "host_main"
leader     = "host_main.gpu1"
wire_quant = "q8_0"

[islands.host_main]
address = "192.0.2.20:30550"
engine  = "accord-engine-strata"
[islands.host_main.units]
gpu1_vram = { use = true, budget = "-1728MiB", layers = "0..32" }
sys_ram   = { use = true, budget = "12GiB", by = "gpu1" }

[islands.mini_pc]
address = "192.0.2.30:30550"
engine  = "accord-engine-llamacpp"
backend = "cpu"
[islands.mini_pc.units]
sys_ram = { use = true, budget = "8GiB", by = "cpu", layers = "32..40" }
```

### 5.4 Key PP Adjustments

- **`wire_quant = "q8_0"`**: Cuts activation transfer roughly in half compared to `bf16` or `f16` on 1GbE and 2.5GbE links (supported: `q8_0`, `bf16`, `f16`, `f32`).
- **`--kv q8`**: Cuts KV cache size roughly in half when VRAM is tight at `ctx >= 32768`. Verify output quality per model.
- **MTP window width and `max_window`**: In heterogeneous 2-host PP (`Strata` + `llamacpp` CPU), verification window width `w = 8` can double verification cost on the downstream stage. Capping it through `Strata` passthrough flags (`-- --max-window 4 --mtp-max-t 4`) gave a large speedup on `Qwen4-35B-A3B` ([BENCHMARKS.md](BENCHMARKS.md) §6). Setting `max_window` in `[local.tune]` or `[islands.<id>.tune]` also updates the coordinator window bound to the minimum across participating stages (still capped by plugin `max_verify_rows`).
- **Prefill sub-splitting with disk spill**: On stages with `disk_spill`, avoid splitting prompts that already fit within `max_chunk` (for example, `ACCORD_PREFILL_SUBSPLIT=auto`; allowed values: `auto`, `on`, `off`; default `auto`).
- **Multi-turn reuse**: To reuse prefixes across turns, set `session_cache_ram = "2GiB"` (or similar) under `[cluster]`. Keep it at `"0"` when benchmarking.

---

## 6. Tuning Expert Fabric EP

### 6.1 Prerequisites and Effective Capacity

- EP requires `local_stage_count == 1` on the host. Neither `[cluster].host` nor `[cluster].leader` can have `role = "expert"`.
- `accord-planner` skips islands with `role = "expert"` (they are excluded from layer splitting).
- The goal is to fit **100% of cold experts in cluster memory (`file_rd = 0`)**. Estimate effective capacity as follows:
  ```text
  Discrete GPU host:
    (Host VRAM - vram_reserve - KV - shared layers)
    + max(0, min(Host RAM cap, free RAM - ram_keep))
    + sum(each EP worker's budget)
    >= total model weight size (excluding shared layers)

  UMA host (do not add VRAM and RAM together):
    max(0, min(Host RAM cap, free RAM - ram_keep) - KV - shared layers) + sum(each EP worker's budget) >= total model weight size (excluding shared layers)
  ```
- Measured example: On `Qwen3.8-Flash-Next-UD-IQ4_XS` (`Strata` host at `30 GiB` + `llamacpp` mini-PC at `22 GiB`), `B1b` (`EMA`, `remote_prefill=off`) covered `8,346/8,346` cold-tail experts (`0` uncovered) with `100,450` suite `file_rd` blobs, reaching `43.73 tok/s` `real T=0`, `35.70 tok/s` `tg128` (`CV 3.5%`), and `30.54 tok/s` at `depth 0`. By contrast, single-host `30 GiB` `B0a-EMA` incurred `214,486` `file_rd` blobs (`39.36 tok/s` `real T=0`, `34.44 tok/s` `tg128` at `CV 31.2%`, `18.27 tok/s` at `depth 0`) and `B0a` incurred `263,687` `file_rd` blobs (`27.09 tok/s` `tg128` at `CV 53.0%`) ([BENCHMARKS.md](BENCHMARKS.md) §4).

### 6.2 Example: Schema-Valid 2-Host EP `cluster.toml`

`cluster.toml` has no dedicated `expert_budget` or `routing` keys (unknown keys fail validation). Configure EP workers with `role = "expert"` and a unit `budget`.

```toml
[cluster]
host       = "host_main"
leader     = "host_main.gpu1"
wire_quant = "q8_0"

[islands.host_main]
address = "192.0.2.20:30550"
engine  = "accord-engine-strata"
[islands.host_main.units]
gpu1_vram = { use = true, budget = "-1728MiB" }
sys_ram   = { use = true, budget = "24GiB", by = "gpu1" }

[islands.mini_pc]
address = "192.0.2.30:30550"
role    = "expert"
engine  = "accord-engine-llamacpp"
backend = "cpu"
[islands.mini_pc.units]
sys_ram = { use = true, budget = "20GiB", by = "cpu" }
[islands.mini_pc.tune]
threads         = "8"
io_timeout_secs = "600"
```

To pin the EP worker's listening port instead of using a dynamic port, set `expert_port = 30552` in worker-side `local.toml` or pass `accord link --expert-port 30552` when starting standby on the worker (host `[local]` settings do not propagate to remote workers).

For adding Android or iOS / iPadOS workers (pairing, USB AOA / `usbmuxd` loopback port matching, and example `cluster.toml` snippet), see [AI_SETUP.md](AI_SETUP.md) §4 and the mobile READMEs ([Android](../mobile/android/README.md), [iOS / iPadOS](../mobile/ios/README.md)).

### 6.3 Standalone Launch and Reconnect Cache

To start an EP worker standalone:

```bash
accord-engine-llamacpp --accord-expert-worker --backend cpu --threads 8 --max-ram-gib 20 --io-timeout-secs 600
```

Reconnecting with the same model hash and assignment uses `KEEP_EXISTING`, transferring `0 B` of weights and completing reload in milliseconds.

### 6.4 Routing-Frequency Profile (`accord-engine-strata` Only)

- Set `STRATA_PROFILE_EMA_PATH=/path/to/profile.ema` to have `accord-engine-strata` save routing frequency as a binary EMA (`prev * 0.80 + turn_heat`) after each turn and apply it to GPU and RAM residency order on the next startup.
- The file does not need to exist beforehand; it is created automatically and updated atomically. When using a warmed profile, pair it with `STRATA_RAM_ADAPT=0` so experts in host RAM are not evicted to SSD.
- `Accord` core and `accord-engine-llamacpp` do not provide persistent EMA profiling.

---

## 7. Unmeasured Topologies (Hypotheses and Guardrails)

> The entries below are hypotheses not yet measured by the maintainers. They are not measured results; community reports are welcome.

- **High-bandwidth GPU (e.g. RTX) + large UMA device (e.g. DGX Spark, Strix Halo, high-RAM Mac)**: Place the high-bandwidth GPU on Stage 0 (or as the EP host), and put the large UMA device on a downstream `Stage`/`Tail` or as an EP worker. EP assumes a low-latency wired link (e.g. RTT `< 0.4 ms`). Do not add UMA VRAM and RAM together; leave headroom for the OS and scratch buffers.
- **Mixed NVIDIA + AMD (CUDA + ROCm / Vulkan)**: Connect them as separate PP stage processes and set `engine` and `backend` explicitly per island. Watch `--max-chunk` during long prefills on Linux RADV.

---

## 8. Appendix: Engine-Specific Advanced Knobs

Use these only when needed, after completing the baseline tuning above.

- **`STRATA_UNBUFFERED_LOAD=1` (Windows + `Strata`)**: Prevents the Windows mapped working set from ballooning during the initial 20 GiB-class remote expert transfer.
- **Do not force `STRATA_PCIE_FAST_LINK=1` over 1GbE EP**: Offloading all local RAM misses away from the host CPU pool breaks overlap between host CPU compute and 1GbE RPC. On `125B UD-IQ4_XS` 2-host 1GbE EP, exposed remote wait rose from `72.9%` to `98.9%` and Japanese decode slowed by `4.5%`. `accord-engine-strata` `v0.6.0` suppresses this automatically when remote experts are active.
- **Watch out for `STRATA_RAM_ADAPT=1`**: This is a numeric file limit parsed with `atoi` (default `12`), not a boolean. Setting `=1` cuts the adaptation file-cap by 12×. Use `=0` to disable it.
- **`-- --draft-conf 0.70` (`Strata`)**: Lowering this threshold (e.g. to `0.35`) when disk spill is active sharply increases NVMe reads and hurts throughput.
- **`--hexagon-sessions 2` (Android Hexagon)**: `accord-engine-llamacpp` and `accord-engine-experimental-mobile` split work across two sessions using contiguous partitioning (Painter's Partition DP) rather than round-robin to reduce session-switching overhead.
