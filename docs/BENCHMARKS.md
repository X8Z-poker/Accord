# Accord `v0.6.0` Benchmarks & Methodology

This document records the public benchmark results for Accord `v0.6.0` across 100% MIT-licensed engine plugins. Every measurement pairs speed and memory figures with exact model quantization, context length, KV cache format, hardware, network transport, and host RAM budget conditions.

---

## 1. Measurement Rules

- **Host RAM Budget Modes**:
  - **`RAM-capped`** (e.g., `host_ram_budget = 30 GiB`): pins host RAM to an explicit cap and logs `start_OS_free` and `min_OS_free` to report remaining OS and application headroom.
  - **`Unbounded`** (no host RAM cap, `-4 GiB` headroom): pins as much free host RAM as available. On 64 GiB Windows 11, reproducing 125B `Unbounded` runs requires setting `C:\pagefile.sys` initial size to `32,768 MB` (`32 GiB`) so Windows virtual commit limits do not clamp `Strata` before physical RAM is filled.
- **Standalone Harness ([`tools/accord_bench.py`](../tools/accord_bench.py))**:
  - Discards 1 warmup request before timed trials; `pp`, `tg`, and `real` use 3 repeats (`--warmup 1 --repeats 3`, reporting median, range, and sample CV%), while `depth` runs a single pass (`n = 1`).
  - Evaluates cold prefill (`pp`, `max_tokens = 1`), short greedy decode (`tg128`), 4 original `real` prompts (`code`, `en_tech`, `ja_design`, `ja_tech`), context depth ladders (`depth`), 6 deterministic `sanity` checks (`S1`–`S6`), and deterministic `garbled` detection.
  - `decode_tps` assumes `b_first = 1`, `prompt_tps = prompt_tokens / ttft_s` (includes HTTP/SSE), memory telemetry samples between requests, and `Accord` gateway omits `cached_tokens` (cold prefill relies on `--bust-cache` client nonce + `cache_prompt = false` and `session_cache_ram = "0B"` in `cluster.toml`).
- **Honest Reporting**:
  - Both wins and slower or degraded conditions (tight host RAM, 1GbE prefill overhead, or repetition loops) are reported with observed causes.

---

## 2. Test Hardware (Consumer Local Gear)

- **Main PC (Windows 11)**: Intel Core i5-14600K (`6P+8E = 20T`, `18T` for CPU MoE), NVIDIA RTX 4070 Ti SUPER 16 GiB (`sm_89`, `672 GB/s`, WDDM `--vram-reserve 1728 MiB`), 64 GiB (`63.75 GiB` usable) dual-channel DDR4, NVMe SSD. Windows `C:\pagefile.sys` initial size was set to `32,768 MB` (`32 GiB`, `95.75 GiB` commit limit) for 125B `Unbounded` runs.
- **Mini-PC (Ubuntu 24.04)**: AMD Ryzen 7 5825U (`8C/16T`, pinned `8T` CPU AVX2, `-march=native`), 32 GiB DDR4 (`30.2 GiB` OS usable), wired 1GbE LAN (`1000 Mbps`).
- **Tablet (iPadOS)**: iPad Air M3 (8 GiB unified memory, Metal backend, connected via USB 3.2 CDC-NCM).
- **Phone (Android)**: Nothing Phone (3) (16 GiB RAM, used in 4-OS EP) and POCO F7 (12 GiB RAM, used in 4-OS PP) — both `SM8735`, Hexagon HTP v73 NPU, connected via USB 2.0 AOA.

---

## 3. Benchmark 1: Same-Engine Direct Showdown (`llama.cpp` `5dbb1917`, 100% MIT)

Measured on **2026-12-18** with [`tools/accord_bench.py`](../tools/accord_bench.py) (`--suite quick --pp-lengths 512,2048 --tg-tokens 128 --real-tokens 300 --real-temps 0.0 --warmup 1 --repeats 3 --bust-cache`) between the Main PC (CUDA `sm_89`) and Mini-PC (CPU AVX2 `8T`) over wired 1GbE LAN.

### Conditions
- **Model**: `Qwen3.6-35B-A3B-Q4_K_M.gguf` (`19.02 GiB`, 40 layers, 256 experts, 8 active/tok). Exceeds 16 GiB VRAM.
- **Identical Kernels**: All 7 arms use upstream `ggml-org/llama.cpp` commit `5dbb1917` (`accord-engine-llamacpp` keeps `ggml/` at zero diff).
- **Common Settings**: `ctx = 16384`, `kv = q8_0`, `thinking = off`, prompt caching disabled (`--no-cache-prompt` / `session_cache_ram = "0B"`), `0` layers on PC host CPU RAM in PP/RPC modes.
- **Upstream Windows `ggml-rpc` note**: On Windows MSVC (1 MiB default stack), upstream `llama-server` with `--rpc` hit `STATUS_STACK_OVERFLOW` (`0xC00000FD`) during recursive graph serialization on 40-layer `qwen35moe`. The baseline binary was given a 16 MiB stack reserve via `editbin /STACK:16777216` with zero source edits.

### Results (3-Repeat Median, All `sanity 6/6`, `garbled 0/0`)

| Setup | Cold / Warm Load | `pp2048` (tok/s) | `tg128` (tok/s) | `real T=0` (tok/s) | PC VRAM / Mini-PC `MemAvail_min` (MiB) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Single-PC baseline (`25L` GPU + `15L` RAM, `18T`) | `8.47 s` / `—` | `718.94` | `59.62` | `61.15` | `14,835` / `—` (single host) |
| Upstream `ggml-rpc` (`25+15L`, `8T`) | `83.64 s` (no `-c`) / `39.04 s` (`-c`) | `145.88` | `16.80` | `15.21` | `13,145` / `17,732` |
| `Accord` PP (`none`, `25+15L`, `mmap`) | `78.19 s` / `8.32 s` | `162.33` | `24.10` | `22.95` | `14,060` / `18,110` |
| `Accord` PP + `Q4_0` MTP (`25+15L`, `mmap`, MTP) | `—` / `10.18 s` | `154.51` | **`31.88`** | **`33.70`** | `14,210` / `18,214` |
| `Accord` EP (`none`, `40%` remote) | `96.63 s` / `12.91 s` (5.87 GiB test) | **`204.13`** | `26.22` | `27.00` | `12,858` / `18,015` |

<details>
<summary>Full 7-arm table, per-prompt breakdown, warm restart / RPC MTP checks, and mmap vs. --no-mmap RSS accounting</summary>

| Arm (identical `5dbb1917` kernels) | Startup / Warm Restart | `pp512` / `pp2048` tok/s | `tg128` (med / CV%) | `real T=0` (med / CV%) | `real` Breakdown (`code / en_tech / ja_design / ja_tech`) | PC VRAM / `min OS_free` (MiB) | Mini-PC `RssAnon / RssFile / VmRSS / VmSwap / MemAvailable_min` (MiB) |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| **`s0_single`**: PC `llama-server` (`CUDA0`, `--cpu-moe`, `18T`) | `12.79 s` / `—` | `283.14` / `306.77` | `32.37` (2.0%) | `31.22` (3.9%) | `31.20 / 31.28 / 31.43 / 29.80` | `4,044` / `15,580` | `—` (single host) |
| **`s0b_single_25_15`**: PC `llama-server` (`CUDA0`, `--n-cpu-moe 15`, `18T`) | `8.47 s` / `—` | `659.32` / `718.94` | `59.62` (2.0%) | `61.15` (4.4%) | `59.76 / 64.49 / 59.53 / 62.50` | `14,835` / `15,124` | `—` (single host) |
| **`a0_rpc` (clean re-run)**: Upstream `ggml-rpc` (`25+15L`, plaintext TCP, `8T`) | `83.64 s` (no `-c`) / `39.04 s` (`-c`) | `119.17` / `145.88` | `16.80` (0.4%) | `15.21` (1.8%) | `15.15 / 15.19 / 15.24 / 15.08` | `13,145` / `28,469` | `7,828 / 6 / 7,833 / 0 / 17,732` |
| **`a1_pp_mmap`**: `Accord PP` (`--drafter none`, `25+15L`, `HeadOutput`, `q8_0`, `mmap`) | `78.19 s` (xfer `69.87 s`) / `8.32 s` | `170.03` / `162.33` | `24.10` (10.2%) | `22.95` (1.1%) | `23.05 / 22.77 / 23.07 / 22.89` | `14,060` / `26,146` | `6,699 / 7,055 / 13,754 / 0 / 18,110` |
| **`a1b_pp_nommap`**: `Accord PP` (`--drafter none`, `25+15L`, `HeadOutput`, `q8_0`, `--no-mmap`) | `—` / `8.99 s` | `159.55` / `153.48` | `22.34` (9.8%) | `21.73` (3.1%) | `22.34 / 21.54 / 22.90 / 21.71` | `14,057` / `26,077` | `7,265 / 9 / 7,274 / 0 / 17,650` |
| **`a2_pp_mtp`**: `Accord PP` (`--drafter mtp`, `Q4_0 MTP`, `25+15L`, `HeadOutput`, `q8_0`) | `—` / `10.18 s` | `160.01` / `154.51` | **`31.88`** (6.2%) | **`33.70`** (16.7%) | `46.20 / 31.98 / 33.76 / 33.67` | `14,210` / `33,792` | `6,702 / 7,055 / 13,757 / 0 / 18,214` |
| **`a3_ep`**: `Accord EP` (`--drafter none`, 40% remote = `4,080` exp, `auto moe_cache=7853 MiB`) | `96.63 s` (`6.72 GiB` in `73.08 s`) / `12.91 s` (5.87 GiB test) | **`176.50`** / **`204.13`** | `26.22` (1.6%) | `27.00` (4.7%) | `27.23 / 27.01 / 25.75 / 26.99` | `12,858` / `19,704` | `6,922 / 8 / 6,930 / 0 / 18,015` |

- **Mini-PC memory accounting (`mmap` vs `--no-mmap`)**: In `a1_pp_mmap`, Mini-PC `VmRSS` (`13,754 MiB`) splits into `RssAnon 6,699 MiB` plus reclaimable `RssFile 7,055 MiB`, leaving **`MemAvailable_min = 18,110 MiB`** — **`378 MiB` more free RAM** than clean `a0_rpc` (`17,732 MiB`). Enabling `--no-mmap` (`a1b_pp_nommap`) drops `VmRSS` to `7,274 MiB` (`RssAnon 7,265`, `RssFile 9`, `MemAvailable_min 17,650 MiB`).
- **Host `OS_free` & EP warm restart (`5.87 GiB` test)**: The clean `a0_rpc` re-run (`start / min OS_free = 32.9 / 27.8 GiB`, pre-launch free RAM `52.14 GiB`) matched the `Accord` host baseline. In a separate `--cache-dir` warm-restart test for `a3_ep` (`5.87 GiB` cached, separate from the `96.63 s` / `6.72 GiB` / `4,080`-expert run above), cold startup took `76.69 s` (`reused 0/3,560`) and warm restart took **`12.91 s`** (`12.88 s` engine + `0.03 s` gateway, `reused 3,560/3,560`, `streamed 0`, **`3.0×`** faster than `a0_rpc -c` warm `39.04 s`).

</details>

### Key Takeaways (Benchmark 1)
- **Versus single-host baselines**: When PC host RAM has `15 GiB` to spare for 15 CPU-offloaded MoE layers (`s0b_single_25_15`), single-machine execution is much faster (`61.15 tok/s` `real`, `718.94 tok/s` `pp2048`). Accord is for cases where you cannot or do not want to spend that host RAM (or when the model exceeds single-host RAM).
- **Versus `ggml-rpc`**: On identical `5dbb1917` kernels with the same `--drafter none` baseline, `Accord PP` (`a1_pp_mmap`) is **`1.51×`** faster (**`22.95` vs `15.21 tok/s`** `real`, `24.10` vs `16.80 tok/s` `tg128`) and `Accord EP` (`a3_ep`) is **`1.78×`** faster (**`27.00 tok/s`**, `pp2048 204.13 tok/s`) over authenticated `HMAC-SHA256` TCP. Warm restarts take **`8.32 s`** (`Accord PP`) and **`12.91 s`** (`Accord EP`, separate `5.87 GiB` cache test, `reused 3,560/3,560`) vs **`83.64 s`** (`39.04 s` with `rpc-server -c`). Adding Accord `Q4_0` MTP speculative decoding (`a2_pp_mtp`) reaches **`33.70 tok/s`** `real` (`31.88 tok/s` `tg128`). Upstream `llama-server --rpc` also supports `--spec-type draft-mtp` (1-prompt check at `T=0`: `21.86 tok/s`, still slower than `a3_ep` without a drafter and `a2_pp_mtp`).

---

## 4. Benchmark 2: 125B Single-Host & 2-Host EP (`Strata 0.1.81` × `llamacpp 8T`, 1GbE)

Measured on **2026-12-18** with [`tools/accord_bench.py`](../tools/accord_bench.py) (`--pp-lengths 512,2048,8192 --tg-tokens 128 --real-tokens 600 --real-temps 0.0,0.7 --top-p 0.9 --depths 0,8192,24576,49152 --depth-tokens 256 --warmup 1 --repeats 3 --bust-cache`).

### Conditions
- **Model**: `Qwen3.8-Flash-Next-UD-IQ4_XS` (`48` layers × `512` experts) + `DFlash2` (`Qwen3.8-Flash-Next-DFlash2-q4_0-selq4.gguf`), `ctx = 65536`, `kv = q8` (`int8`), `thinking = off`, `session_cache_ram = "0B"` (Native `Strata`: `--conversation-cache-mib 0 --prompt-cache 0`).
- **Host / Worker**: Main PC runs `Strata 0.1.81` or `accord-engine-strata` (`CUDA 0..48`, `--vram-reserve 1728`, `wire_quant = q8_0`, `STRATA_UNBUFFERED_LOAD = 1`); in 2-host EP arms, Mini-PC runs `accord-engine-llamacpp --accord-expert-worker --backend cpu --threads 8 --max-ram-gib 22`.
- **Native `Strata` arms**: Both `B0_native_default_56g` (`Unbounded`, pre-launch free RAM `55.30 GiB`) and `B0_native_30g_default` (`--resident-budget-gib 30`, pre-launch free RAM `51.27 GiB`) run direct `strata.exe` + `server.py` with upstream `sm_89` defaults (`--spec 6 --draft-conf 0.7`, `--prefill auto -> 8192`, shipped `expert-profile.bin` `STRP`, no Accord).
- **EMA profile provenance**: `B0a-EMA`, `B1b`, and `B1c` use a built-in MIT `STRATA_PROFILE_EMA_PATH` profile (`ACRDEMA1` v1, `sha256:1885aee2...`) generated on a separate 2026-12-11 Japanese corpus prior to `accord_bench.py`.

### Main Results (5 Key Setups, All `status = complete`, `sanity 6/6`, `garbled 0/0`)

| Setup | Host `min OS_free` | `pp8192` (tok/s) | `tg128` (`CV%`) | `real T=0 / T=0.7` (tok/s) | `depth 0 / 48k` dec (tok/s, `n=1`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Upstream `Strata 0.1.81` direct (`Unbounded`, defaults, `55.3 GiB` free) | `0.33 GiB` | `1,042` | `41.8` (`8.4%`) | `43.6 / 40.2` | `28.1 / 38.9` |
| `Accord` single-host (`Unbounded`, `57.0 GiB` free, 100% decode resident) | `1.98 GiB` | **`1,334`** | `41.3` (`24.4%`) | **`51.1 / 48.5`** | `28.5` / **`50.1`** |
| `Accord` single-host (`30 GiB` cap, no profile) | `12.8 GiB` | `1,049` | `27.1` (`53.0%`) | `41.5 / 41.1` | `17.1 / 41.8` |
| `Accord` 2-Host EP (`30+22 GiB`, no profile, default `remote_prefill=off`) | `14.4 GiB` | `1,054` | `29.6` (`6.1%`) | `31.1 / 29.6` | `26.1 / 24.7` |
| **`Accord` 2-Host EP (`30+22 GiB`, `EMA` profile, default `remote_prefill=off`)** | **`14.1 GiB`** | `1,002` | `35.7` (**`3.5%`**) | `43.7 / 41.7` | **`30.5`** / `37.8` |

<details>
<summary>Additional arms (B0_native_30g_default, B0a-EMA, B1c remote_prefill=on), full TTFT/depth/Mini-PC RSS, and uncached 4-turn agent suite</summary>

#### Full 8-Arm Detail Table

| Arm | Setup / RAM Budget / Profile | Host `start / min OS_free` (MiB) | `ram_comp` / `file_rd` (blobs) | `pp512` / `pp2048` / `pp8192` tok/s | `tg128` (med / CV%) | `real T=0` (tok/s, TTFT s) | `real T=0.7` (tok/s) | `depth 0 / 8k / 24k / 48k` dec tok/s (`0` TTFT s, `n=1`) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| **`B0_native_default_56g`** | Native `Strata 0.1.81` direct, upstream defaults (`55.30 GiB` free, shipped `STRP`) | `5,878` / **`341`** | `48.62 GiB` / `60,473` | **`232.19`** / **`527.57`** / `1,042.06` | **`41.80`** (8.4%) | `43.60` (`1.305`) | `40.24` | `28.05` (`0.922`) / `26.26` / `37.38` / `38.93` |
| **`B0_native_30g_default`** | Native `Strata 0.1.81` direct, `30 GiB` cap, upstream defaults + shipped `STRP` | `19,050` / `17,910` | `30.00 GiB` / `743,979` | `142.90` / `304.51` / `917.19` | `25.21` (11.8%) | `19.37` (`1.917`) | `17.62` | `10.17` (`3.082`) / `13.90` / `20.80` / `22.79` |
| **`B0b_clean`** | `Accord` single-host `Unbounded` (`56.97 GiB` free, `profile=none`, 100% decode resident) | `4,900` / `2,025` | **`50.71 GiB`** / `66,308` (`0` decode) | `154.99` / `405.32` / **`1,334.33`** | `41.33` (24.4%) | **`51.08`** (`2.467`) | **`48.51`** | `28.48` (`0.943`) / **`34.14`** / **`45.32`** / **`50.10`** |
| **`B0a`** | `Accord` single-host `30 GiB`, `profile=none` | `16,157` / `13,075` | `30.00 GiB` / `263,687` | `87.92` / `275.80` / `1,048.67` | `27.09` (53.0%) | `41.48` (`3.893`) | `41.06` | `17.10` (`2.563`) / `28.43` / `34.85` / `41.77` |
| **`B0a-EMA`** | `Accord` single-host `30 GiB`, separate-corpus `EMA` | `17,918` / `15,013` | `30.00 GiB` / `214,486` | `92.50` / `262.90` / `998.96` | `34.44` (31.2%) | `39.36` (`3.696`) | `37.35` | `18.27` (`2.388`) / `25.20` / `35.55` / `38.22` |
| **`B1a`** | `Accord` 2-Host EP `30+22 GiB`, `profile=none`, `remote_prefill=off`, `0` uncovered | `18,069` / `14,726` | `30.00 + 19.29 GiB` / `100,646` | `88.02` / `261.45` / `1,053.99` | `29.61` (6.1%) | `31.09` (`4.908`) | `29.60` | `26.12` (`0.944`) / `24.57` / `25.80` / `24.73` |
| **`B1b`** | `Accord` 2-Host EP `30+22 GiB`, `EMA`, default `remote_prefill=off`, `0` uncovered | `17,890` / **`14,483`** | `30.00 + 19.29 GiB` / `100,450` | `91.08` / `264.35` / `1,001.94` | `35.70` (**3.5%**) | **`43.73`** (`3.828`) | **`41.73`** | **`30.54`** (**`0.781`**) / `33.61` / `38.23` / `37.80` |
| **`B1c`** | `Accord` 2-Host EP `30+22 GiB`, `EMA`, opt-in `remote_prefill=on`, `0` uncovered | `17,681` / `14,354` | `30.00 + 19.27 GiB` / `88,150` | `125.37` / `151.41` / `158.12` | `35.66` (8.4%) | `45.19` (`2.817`) | `43.60` | `30.13` (`0.807`) / `32.72` / `37.66` / `41.43` |

- **2-Host EP Mini-PC memory** (`RssAnon / RssFile / VmRSS / VmSwap / MemAvailable_min`, MiB):
  - `B1a`: `19,801 / 8 / 19,809 / 0 / 5,479` (`8,428/8,428` cold-tail experts covered, `0` uncovered).
  - `B1b`: `19,807 / 8 / 19,815 / 0 / 5,472` (`8,346/8,346` cold-tail experts covered, `0` uncovered).
  - `B1c`: `19,845 / 8 / 19,853 / 0 / 5,357` (`8,339/8,339` cold-tail experts covered, `0` uncovered).
- **Uncached 4-turn `agent` suite (`session_cache_ram = "0B"`, `T1 / T2 / T3 / T4` decode tok/s)**:
  - `B1a`: `28.67 / 29.42 / 31.41 / 37.66` tok/s.
  - `B1b`: `38.09 / 50.37 / 41.70 / 51.29` tok/s.
- **Note on `B0_native_30g_default`**: Direct `strata.exe` (`startup 23.07 s`, `vram_peak 13,975 MiB`, `sanity 6/6`, `garbled 0/0`) automatically selected unbuffered file reads for the remaining `19.9 GiB` expert tier, but without online `ram_adapt` promotion or remote offloading it issued `743,979` file blob reads (`1,935,195 MB`), holding `real T=0 / T=0.7` to `19.37 / 17.62 tok/s` (`tg128 25.21 tok/s`).
- **4-prompt `real T=0` breakdown (`code / en_tech / ja_design / ja_tech`, tok/s)**:
  - `B0_native_default_56g`: `51.57 / 44.79 / 41.16 / 41.06`
  - `B0_native_30g_default`: `14.44 / 24.28 / 18.61 / 19.50`
  - `B0b_clean`: `58.07 / 51.08 / 51.16 / 46.33`
  - `B0a`: `44.37 / 44.40 / 40.05 / 40.21`
  - `B0a-EMA`: `47.65 / 40.81 / 37.89 / 37.78`
  - `B1a`: `40.20 / 31.30 / 30.40 / 30.07`
  - `B1b`: `44.41 / 46.88 / 41.04 / 49.15`
  - `B1c`: `43.79 / 46.94 / 39.88 / 50.24`

</details>

### Key Takeaways (Benchmark 2)
- **Host RAM headroom at bare-metal speed (`B1b` vs `B0_native_default_56g`)**: `B1b` (`30+22 GiB` EP with EMA, default `remote_prefill=off`) matches bare-metal upstream `Strata` default throughput (`real T=0`: `43.73 vs 43.60 tok/s`; `T=0.7`: `41.73 vs 40.24 tok/s`) with **`+13.8 GiB` more host `min OS_free` (`14.14 GiB` vs `0.33 GiB`) by offloading `19.3 GiB` to a 32 GiB mini-PC**. It reaches **`85.6%`** of 100%-resident single-host `B0b_clean` (`51.08 tok/s`), holds `tg128` CV at **`3.5%`**, and leads `depth 0` at **`30.54 tok/s` (`0.781 s` TTFT)**.
- **Same `30 GiB` budget comparison (`B1b` / `B0a` vs `B0_native_30g_default`)**: Under an identical `30 GiB` host RAM budget with upstream `sm_89` defaults enabled, `Accord` 2-Host EP (`B1b`) beats `B0_native_30g_default` by **`2.26×`** at `T=0` (**`43.73` vs `19.37 tok/s`**), **`2.37×`** at `T=0.7` (**`41.73` vs `17.62 tok/s`**), and **`1.42×`** on `tg128` (`35.70` vs `25.21 tok/s`) while cutting `file_rd` by `86.5%` (`100,450` vs `743,979`). Even single-host `Accord` (`B0a`, `no profile`) reaches **`2.14×`** (`41.48` vs `19.37 tok/s` at `T=0`) and **`2.33×`** (`41.06` vs `17.62 tok/s` at `T=0.7`) via online `ram_adapt` promotion (`263,687` vs `743,979` `file_rd`).
- **Unbounded single-host & EMA variance notes**: `B0b_clean` (`51.08`) beat `B0_native_default_56g` (`43.60`) due to higher pre-launch free RAM (`56.97` vs `55.30 GiB` -> `50.71` vs `48.62 GiB` `ram_comp`), `--spec 8` vs `6`, and `STRATA_UNBUFFERED_LOAD=1`; on `30 GiB` single-host, `B0a-EMA` (`39.36`) trailed `B0a` (`41.48`) because startup PCIe probing chose `pcie=256/256` vs `90/256`.
- **Honest trade-offs and losses**:
  - **Short/medium prompt TTFT**: Native `Strata` (`B0_native_default_56g`) leads `pp512` (`232.19 vs 91.08–154.99 tok/s`), `pp2048` (`527.57 vs 264.35–405.32 tok/s`), and `real` TTFT (`1.305 s vs 2.467–3.828 s`) because native `Strata` sizes prefill loans to prompt length (`STRATA_PREFILL_TAIL_LOAN`), whereas `accord-engine-strata` (`ensure_prefill_lent`) enters full `8192`-aligned chunk lending once prompts reach `65+` tokens.
  - **Peak warm throughput when RAM is abundant**: With `56.97 GiB` free before launch and 100% decode residency (`50.71 GiB` pinned, `0` decode file reads), single-host `B0b_clean` wins peak `real` (`51.08 tok/s`), `pp8192` (`1,334.33 tok/s`), and `depth 48k` (`50.10 tok/s`), leaving `2,025 MiB` `min OS_free`.
  - **`remote_prefill=on` (`B1c`)**: Cuts `file_rd` further (`88,150 vs 100,450`) and slightly improves `pp512` (`125.37 vs 91.08 tok/s`) and `real` (`45.19 / 43.60 tok/s`), but limits long-context prefill over 1GbE (`pp8192` drops from `1,001.94` to `158.12 tok/s`, `depth 48k pp` from `1,111.04` to `123.55 tok/s`). Keep `remote_prefill=off` as default when long prefill throughput matters.
- **EMA profile caveat**: The `ACRDEMA1` profile gives `B1b` a large gain over cold `B1a` (`dispatched` remote steps halved and exposed remote wait down `66.9%`), but it was trained on a separate Japanese corpus before `accord_bench.py`. Sudden domain or language shifts lose initial routing benefit until the online EMA adapts.

---

## 5. Benchmark 3: 125B 4-OS × 4-Accelerator EP vs. PP (Wired)

Measured on **2026-12-18 to 2026-12-19** with [`tools/accord_bench.py`](../tools/accord_bench.py) (`--suite default --pp-lengths 512,2048,8192 --tg-tokens 128 --real-tokens 600 --real-temps 0.0,0.7 --top-p 0.9 --depths 0,8192,24576,49152 --depth-tokens 256 --warmup 1 --repeats 3 --bust-cache`).

### Conditions
- **Model**: `Qwen3.8-Flash-Next-UD-IQ4_XS` (`48` layers × `512` experts) + `DFlash2` (`Qwen3.8-Flash-Next-DFlash2-q4_0-selq4.gguf`), `ctx = 65536`, `kv = q8`, `wire_quant = q8_0`, `thinking = off`, `session_cache_ram = "0B"`.
- **4-OS × 4-Accelerator Topology**:
  - **Win11 Host**: `accord-engine-strata` (`CUDA`, RTX 4070 Ti SUPER 16 GiB, `--vram-reserve 1728`; `28 GiB` host RAM cap in EP, `0..32` `HeadOutput` in PP).
  - **Ubuntu Linux (Mini-PC)**: `accord-engine-llamacpp` (`CPU` AVX2 `8T`), wired 1GbE LAN (EP over direct TCP; PP `34..47` stage over WireGuard on the same 1GbE link).
  - **iPadOS**: iPad Air M3 (8 GiB UMA, Metal), USB 3.2 CDC-NCM (`164.4–198.7 MiB/s`).
  - **Android**: `accord-engine-experimental-mobile` (`hexagon_transcode = off`, native `IQ4_XS`, `threads = 6`, USB 2.0 AOA `18.6–21.65 MiB/s`). EP ran with Nothing Phone (3) (16 GiB RAM, 2 Hexagon HTP v73 sessions); PP ran with POCO F7 (12 GiB RAM, 1 Hexagon HTP v73 session, `usable_vram = 4,345 MiB`). Both use Snapdragon 8s Gen 4 (`SM8735` Hexagon HTP v73).

### Main Results (Same-Drafter `DFlash2` Comparison, All `sanity 6/6`, `garbled 0/0`)

| Setup | Host `min OS_free` | `pp8192` (tok/s) | `real T=0 / T=0.7` (tok/s) | `depth 48k` dec / pp (tok/s, `n=1`) | Load / Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`4-OS EP (K=0, EMA, DFlash2)`** | **`19.5 GiB`** | **`925.3`** | **`30.42 / 28.20`** | **`25.00 / 1,010.3`** | `214.0 s` startup; `0` uncovered |
| `4-OS PP (HeadOutput, DFlash2)` | `14.3 GiB` | `65.4` | `14.68 / 14.38` | `12.04 / 72.0` | `31.8 s` warm; `2,463` rollback tokens / `0` errors |
| *Ref: `2-Host EP (B1b, 30+22 GiB)`* | `14.1 GiB` | `1,001.9` | `43.73 / 41.73` | `37.80 / 1,111.0` | `273.7 s` startup; `0` uncovered |

<details>
<summary>Full 4-arm table (including K=7 EP and drafter=none PP), per-worker EP breakdown, and per-device telemetry</summary>

#### Full 4-Arm Detail Table

| Arm | Setup / Placement | Startup / Warm (s) | Host `min OS_free` (MiB) / `vram_peak` | `pp512` / `pp2048` / `pp8192` (tok/s) | `tg128` (med / CV%) | `real T=0` / `T=0.7` (tok/s) | `depth 0 / 8k / 24k / 48k` dec (`48k` pp) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :--- |
| **`4-OS EP (K=7, EMA)`** | Host `28G` + Mini-PC `13.38G (12L)` + iPad `2.82G (7L)` + NP3 `5.45G (7L)` | `328.14` / `—` | `19,186` / `14,231` (`88,322` `file_rd`) | `77.62` / `232.48` / **`946.13`** | **`23.24`** (4.2%) | `29.44` / `28.01` | `17.07` / `18.06` / `19.78` / `20.15` (`977.53`) |
| **`4-OS EP (K=0, EMA)`** | Host `28G` + Mini-PC `14.00G (42L)` + iPad `4.71G (5L)` + NP3 `2.94G (3L)` | `214.03` / `—` | **`19,941`** / `14,243` (`90,376` `file_rd`) | **`78.42`** / `228.73` / `925.30` | `23.22` (5.1%) | **`30.42`** / **`28.20`** | **`19.40`** / **`20.41`** / `18.26` / **`25.00`** (`1,010.27`) |
| **`4-OS PP (drafter=none)`** | `0..32` CUDA + `32..34` NP3 Hex + `34..47` CPU `8T` + `47..48` Metal | `~320` / `32.14` | `15,722` / `13,874` (`0` `file_rd`) | `66.50` / `69.14` / `67.89` | `11.26` (3.8%) | `10.49` / `10.52` | `10.24` / `9.92` / `10.47` / `10.40` (`74.42`) |
| **`4-OS PP (DFlash2)`** | `0..32` CUDA + `32..34` POCO F7 Hex + `34..47` CPU `8T` + `47..48` Metal (`n_rs_seq=7`) | `—` / **`31.84`** | `14,598` / `14,924` (`0` `file_rd`) | `64.40` / `66.41` / `65.44` | `15.26` (5.1%) | `14.68` / `14.38` | `11.33` / `12.29` / `12.29` / `12.04` (`72.00`) |

- **Hardware & Android device note**: Both Android phones use Snapdragon 8s Gen 4 (`SM8735` Hexagon HTP v73). The 4-OS EP arms (`K=7` and `K=0`) ran with Nothing Phone (3) (16 GiB RAM, 2 Hexagon sessions `HTP0:0,HTP0:1`; `5.45 GiB` in `K=7` required `--max-ram-gib 5.8` for Hexagon 3D slab expansion). The 4-OS PP `DFlash2` arm ran with POCO F7 (12 GiB RAM, 1 Hexagon session `HTP0`, `usable_vram = 4,345 MiB`).
- **4-Stage PP `DFlash2` rollback (`n_rs_seq=7`)**: Before `n_rs_seq=7`, `DFlash2` in 4-OS PP hit `llama_memory_seq_rm rollback failed` on the hybrid DeltaNet layers (`34..47`) at the first rollback (`Arm 3` therefore ran with `--drafter none`). With `n_rs_seq=7` enabled (`Arm 4`), `DFlash2` completed all 6,452 windows cleanly (`78.11%` acceptance, `avg_nt = 2.744`, `2,463` rollback tokens across `1,366` windows, `0` errors), boosting `real T=0 / T=0.7` by `+39.9% / +36.7%` and `tg128` by `+35.5%` over `drafter=none`.
- **Per-worker EP breakdown (`s0.log` cumulative `[turn]` counters)**:
  - **`K=7`**: Mini-PC `12L` (`5,197` exp, `13.38 GiB`) `75,017 / 235,639` dispatched/skipped, `exposed_wait 125.4 s`; iPad `7L` (`1,074` exp, `2.82 GiB`) `42,978 / 267,678`, `127.1 s`; Nothing Phone (3) `7L` (`2,085` exp, `5.45 GiB`) `29,365 / 281,291`, `50.8 s`.
  - **`K=0`**: Mini-PC `42L` (`6,219` exp, `14.00 GiB`) `131,179 / 190,997`, `88.6 s`; iPad `5L` (`1,961` exp, `4.71 GiB`) `30,439 / 291,737`, `107.0 s`; Nothing Phone (3) `3L` (`1,102` exp, `2.94 GiB`) `16,903 / 305,273`, `72.2 s`.
  - Because `K=0` fills high-bandwidth Mini-PC and iPad first and places only `2.94 GiB (3L)` on USB 2.0 AOA Android, Android dispatches drop by `42.4%`, iPad dispatches by `29.2%`, total `exposed_wait` by `11.7%` (`267.8 s` vs `303.3 s`), and startup by `34.8%` (`214.03 s` vs `328.14 s`).
- **Per-device thermal & memory telemetry**:
  - **Mini-PC (`RssAnon / RssFile / VmRSS / VmSwap / MemAvailable_post`, MiB)**: `K=7`: `13,753 / 8 / 13,761 / 0 / 11,587`; `K=0`: `14,387 / 8 / 14,395 / 0 / 10,901`; `PP none`: `3,057 / 16,257 / 19,314 / 0 / 22,500`; `PP DFlash2`: `3,117 / 16,257 / 19,374 / 0 / 22,417`.
  - **iPad (`thermal / battery / worker_rss / metal_ws`)**: `K=7`: `nominal / 95% / 108.5 MiB / 5.33 GiB`; `K=0`: `nominal / 90% / 118.4 MiB / 5.33 GiB`; `PP none`: `nominal / 80% / 152.3 MiB / 5.33 GiB`; `PP DFlash2`: `nominal / — / 154.9 MiB / 5.33 GiB`.
  - **Android (`temp / battery / MemAvail_post / app_RSS`)**: `K=7` (NP3): `30.0°C / 100% / 3.41 GiB / 224.8 MiB`; `K=0` (NP3): `29.0°C / 100% / 6.10 GiB / 224.0 MiB`; `PP none` (NP3): `28.0°C / 100% / 6.04 GiB / 232.2 MiB`; `PP DFlash2` (POCO F7): `31.4°C / 79% / 6.85 GiB / 194.0 MiB`.
- **Telemetry accounting notes**: In EP, per-worker layer counts (for example `42L + 5L + 3L = 50L` in `K=0`) can exceed the model's `48` layers because a single layer's remote experts can be split across multiple workers and are counted per participating worker. On iPadOS, `metal_ws = 5.33 GiB` is Metal's `recommendedMaxWorkingSetSize` ceiling reported by iPadOS, not active memory consumption.

</details>

### Key Takeaways (Benchmark 3)
- **Even-drafter 4-OS EP vs. 4-OS PP (`DFlash2` on both)**: `4-OS EP (K=0, EMA)` outperforms `4-OS PP (HeadOutput, DFlash2)` by **`2.07× / 1.96×`** on `real T=0 / T=0.7` (**`30.42 / 28.20`** vs **`14.68 / 14.38 tok/s`**), **`14.1×`** on `pp8192` (**`925.3`** vs **`65.4 tok/s`**), and **`14.0×`** on `depth 48k` prefill (**`1,010.3`** vs **`72.0 tok/s`**, `49.0 s` vs `687.6 s` TTFT), while leaving **`+5.2 GiB`** more Host RAM free (`19.5 GiB` vs `14.3 GiB`).
- **Why EP pulls ahead on 4 OSes**: With `remote_prefill=off`, all 48 layers of prompt prefill execute locally on the host RTX 4070 Ti SUPER instead of crossing USB 2.0 AOA and Mini-PC CPU stage boundaries, and during decode `K=0` routes only the coldest `2.94 GiB` (`3L`) to Android over USB 2.0 AOA. Meanwhile, `2-Host EP (B1b)` remains faster overall (`43.73 tok/s`) when a single 32 GiB wired 1GbE peer can absorb the full `19.3 GiB` cold tail.

---

## 6. Benchmark 4: 35B Cross-Engine MIT PP (`HeadOutput`, 1GbE)

Measured on **2026-12-18 to 2026-12-19** with [`tools/accord_bench.py`](../tools/accord_bench.py) (`--pp-lengths 512,2048,8192 --depths 0,8192,24576,49152 --depth-tokens 256 --tg-tokens 128 --real-tokens 300 --warmup 1 --repeats 3 --bust-cache`):
- **Model**: `Qwen4-35B-A3B` (`UD-Q4_K_XL`), `ctx = 65536`, `kv = q8`, `wire_quant = q8_0`, `thinking = off`, `session_cache_ram = "0B"`.
- **Single-Host Control**: `accord-engine-strata` (`q4_lite` CUDA `0..40`, `--drafter mtp --max-window 4 --mtp-max-t 4`, `--vram-reserve 1728 MiB`; `--real-temps 0.0,0.7`).
- **2-Host Hetero PP**: Stage 0 `accord-engine-strata` (`q4_lite` CUDA `0..32`, `--head-output --drafter mtp --max-window 4 --mtp-max-t 4`, `--vram-reserve 1728 MiB`) × Stage 1 `accord-engine-llamacpp` CPU (`32..40`, `--role stage`, `8T` AVX2, `4.76 GiB` standalone slice; `--real-temps 0.0`). Cold load `89.61 s` (transfer `68.31 s` + startup `21.30 s`), warm restart `19.38 s`.

| Setup | Host `min OS_free` | `pp8192` (tok/s) | `tg128` (`CV%`) | `real T=0` (tok/s) | `depth 48k` dec / `sanity` / `garbled` |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Single-host `Strata` control (`0..40`, `q4_lite`, MTP) | `37.0 GiB` | `1,687.9` | `115.9` (`32.3%`) | `112.46` (`108.20` at `T=0.7`) | `134.22` / `5/6` / `0/24` |
| 2-Host Hetero PP (`Strata 0..32` × `llamacpp 32..40`, MTP) | `28.5 GiB` | `219.3` | `48.2` (`12.1%`) | `49.43` (`4.6%` CV) | `40.10` / `6/6` / `1/12` (`T=0`) |

<details>
<summary>Per-metric breakdown, depth ladder, memory telemetry, and garbled repetition-loop isolation</summary>

- **2-Host Hetero PP breakdown**: `pp512 / pp2048 / pp8192` = `216.96 / 226.54 / 219.27 tok/s`; `real T=0` (`code / en_tech / ja_design / ja_tech`) = `52.38 / 49.34 / 49.74 / 49.10` (range `46.27–54.34`); `depth 0 / 8k / 24k / 48k` decode = `41.96 / 41.37 / 41.39 / 40.10 tok/s`, pipelined prefill = `218.55 / 211.78 / 205.20 tok/s`. PC `min OS_free 29,218 MiB`, `vram_peak 14,326 MiB`. Mini-PC `RssAnon 573 / RssFile 4,882 / VmRSS 5,455 / VmSwap 0 / MemAvailable_min 24,352 MiB`.
- **Single-Host Control breakdown**: Startup `28.41 s`; `pp512 / pp2048 / pp8192` = `790.19 / 1,477.25 / 1,687.86 tok/s`; `depth 0 / 8k / 24k / 48k` decode = `58.62 / 114.36 / 118.94 / 134.22 tok/s`, prefill = `1,849.15 / 1,834.90 / 1,796.08 tok/s`. PC `min OS_free 37,939 MiB`, `vram_peak 13,672 MiB`. `sanity 5/6` (`S4_tool_call` emitted `<tool_call>` as plain text with `tool_calls=[]`).
- **Output check (`garbled`)**: In 2-Host Hetero PP, `tg128` had `0/3` garbled turns and `real` had `1/12` (`real_ja_design_t0_r1` hit `repeated_substring_loop` at `T=0`, while `r2` and `r3` finished cleanly). In the single-host control, all `24/24` `real` trials (`T=0` and `T=0.7`, including `real_ja_design_t0_r1..r3`) finished with `0/24` garbled outputs, isolating the `T=0` repetition loop to the 2-Host PP configuration.

</details>

---

## 7. Accuracy & Parity Verification

All KLD and `ΔPPL` figures below are measured on **934 tokens of `Qwen4-35B-A3B` only** (`125B` and `Strata`-headed KLD are unmeasured; `PP q8_0`'s `-0.039%` `ΔPPL` is within small-sample noise).

### 7.1 Wire Quantization Error (`F32` vs `BF16` / `F16` / `Q8_0`)

Measured on **2026-12-17** on the Main PC using `Qwen4-35B-A3B` (`UD-Q4_K_XL`, 40 layers, `n_embd = 2048`, `row_width = 8192`, `n_vocab = 248,320`).

#### Conditions
- **Evaluation Corpus**: `en_tech` (`250 tok`), `ja_tech` (`332 tok`), and `code_py_rs` (`352 tok`) — **934 teacher-forced tokens** total, plus 3 greedy generation prompts (`128 tok` each).
- **Metrics**: Exact full-vocabulary FP64 KL divergence (`sum_v P_f32(v) * (log P_f32(v) - log P_q(v))`, no top-K truncation) and `ΔPPL = exp(mean_NLL_q) - exp(mean_NLL_f32)` on identical teacher-forced token sequences. Common settings: `kv = f16`, `moe_cache = 4096 MiB`.
- **PP Topology**: 2-stage split (`0..32` + `32..40`) through the exact `accord-wire` codec (batched evaluation; `f32` baseline `PPL = 6.2055`).
- **EP Topology**: 40 layers with a live `accord-engine-llamacpp --accord-expert-worker` (CPU `8T`) over loopback TCP (`127.0.0.1`), `ACCORD_REMOTE_EXPERTS_FRAC=0.35`, `MAX_GIB=14.0`, `ep_batch=1` (matching decode-time remote dispatch; 96.7% live remote TCP; `f32` baseline `PPL = 6.1483`).

#### Pipeline Parallelism (PP: `0..32` + `32..40`, 934 tok)

| Wire Quant | Payload vs `f32` | Mean KLD | p95 KLD | Top-1 Match | PPL | `ΔPPL` (`%ΔPPL`) | Boundary Cos | Boundary L2 Rel | Greedy Prefix (Exact) | `garbled` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `f32` (base) | 1.00× | `0.000000` | `0.000000` | 100.00% | 6.2055 | `+0.000000` (`+0.0000%`) | 1.000000 | 0.00000 | 100.0% (`3/3`) | 0 |
| `bf16` | 2.00× smaller | `7.80e-4` | `3.05e-3` | 99.04% | 6.2082 | `+0.002645` (`+0.0426%`) | 0.999999 | 0.00166 | 17.2% (`0/3`) | 0 |
| `f16` | 2.00× smaller | `7.98e-4` | `3.11e-3` | 98.50% | 6.2157 | `+0.010220` (`+0.1647%`) | 1.000000 | 0.00021 | 9.4% (`0/3`) | 0 |
| `q8_0` | **3.76× smaller** | `8.60e-4` | `3.13e-3` | 98.72% | 6.2031 | `-0.002418` (`-0.0390%`) | 0.999981 | 0.00624 | 15.1% (`0/3`) | 0 |

#### Expert Parallelism (EP: 40 layers, `FRAC=0.35`, `ep_batch=1`, 96.7% live remote TCP, 934 tok)

| Wire Quant | Payload vs `f32` | Mean KLD | p95 KLD | Top-1 Match | PPL | `ΔPPL` (`%ΔPPL`) | Max `\|Δp\|` | Greedy Prefix (Exact) | `garbled` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `f32` (base) | 1.00× | `0.000000` | `0.000000` | 100.00% | 6.1483 | `+0.000000` (`+0.0000%`) | 0.00000 | 100.0% (`3/3`) | 0 |
| `bf16` | 2.00× smaller | `2.46e-2` | `1.17e-1` | 94.33% | 6.2237 | `+0.075346` (`+1.2255%`) | 0.37766 | 8.9% (`0/3`) | 0 |
| `f16` | 2.00× smaller | `1.95e-2` | `8.34e-2` | 94.43% | 6.2554 | `+0.107071` (`+1.7415%`) | 0.29554 | 13.3% (`0/3`) | 0 |
| `q8_0` | **3.76× smaller** | `2.09e-2` | `9.81e-2` | 95.40% | 6.2005 | `+0.052200` (`+0.8490%`) | 0.38155 | 3.1% (`0/3`) | 0 |

#### Key Takeaways
- **Determinism sanity check**: `f32` vs `f32` is 100% deterministic in both PP and EP (`Mean KLD = 0`, `Top-1 = 100.00%`, `3/3` exact greedy match over 128 tokens).
- **Bandwidth vs. accuracy**: `q8_0` cuts wire payload by **3.76×** vs `f32` (34 B per 32-element block vs 128 B). On PP, `q8_0` keeps `|%ΔPPL| ≤ 0.04%` (`-0.0390%`, `Mean KLD = 8.60e-4`, `Top-1 = 98.72%`), matching `bf16` (`+0.0426%`) and `f16` (`+0.1647%`).
- **EP error vs. kernel noise floor**: In EP, quantization error accumulates across all 40 layers of remote expert traffic, so KLD is higher than single-cut PP. Even so, `q8_0` yields the smallest `ΔPPL` (`+0.052200`, `Top-1 = 95.40%`), which is the same order of magnitude as the single-machine `f32` GEMV (`6.1483`, `ep_batch=1`) vs. GEMM (`6.2055`, batched PP) difference (`0.057`).
- **Output quality**: Short greedy prefix overlap reflects standard autoregressive branching when top-2 logits are nearly tied; all quantized runs stayed coherent with `garbled = 0`.

### 7.2 Cross-Engine Parity (`Strata` CUDA × `llamacpp` CPU)

Measured on **2026-12-17** on the Main PC over loopback (`127.0.0.1`) using `Qwen4-35B-A3B` (`UD-Q4_K_XL`, 40 layers, 256 experts/layer, 10,240 total routed experts), `ctx = 4096`, `kv = f16`, `drafter = none`, `temperature = 0.0` (greedy), and `seed = 42`.

#### (a) Natural Noise Floor (Same-Engine `llama.cpp`: CUDA vs. CPU-only `8T`, 934 tok)

Evaluated on the identical 3-domain teacher-forced corpus (`934 tok`) and 3-prompt raw greedy corpus (`128 tok/prompt`) used in §7.1, comparing `llama.cpp` CUDA (`--n-gpu-layers 999 --cpu-moe --moe-cache-mib 4096 --batch 512 --threads 8`) against CPU-only `8T` (`--n-gpu-layers 0 --batch 512 --threads 8`).

| Comparison | Eval Tok | Batch | Mean KLD | p95 KLD | Top-1 Match | PPL (Base → Cand) | `ΔPPL` (`%ΔPPL`) | Max `\|Δp\|` | Greedy LCP (mean / 128) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| **`llama.cpp` CUDA vs. CPU `8T` (noise floor)** | **934** | **512** | **`2.43e-2`** | **`1.06e-1`** | **`93.04%`** (`869/934`) | `6.2055 → 6.2421` | `+0.036590` (`+0.59%`) | `0.39526` | **`4.0` (`3.1%`)** (`0/3`) |
| *Ref: PP wire `q8_0` vs. `f32` (§7.1)* | 934 | 512 | `8.60e-4` | `3.13e-3` | `98.72%` | `6.2055 → 6.2031` | `-0.002418` (`-0.04%`) | `0.06473` | `19.3` (`15.1%`) (`0/3`) |
| *Ref: PP wire `bf16` vs. `f32` (§7.1)* | 934 | 512 | `7.80e-4` | `3.05e-3` | `99.04%` | `6.2055 → 6.2082` | `+0.002645` (`+0.04%`) | `0.07307` | `22.0` (`17.2%`) (`0/3`) |
| *Ref: EP wire `q8_0` vs. `f32` (§7.1)* | 934 | 1 | `2.09e-2` | `9.81e-2` | `95.40%` | `6.1483 → 6.2005` | `+0.052200` (`+0.85%`) | `0.38155` | `4.0` (`3.1%`) (`0/3`) |

#### (b) Mixed-Engine PP / EP vs. Single-Machine `Strata` CUDA (`accord dev up`)

Measured end-to-end with chat template (`enable_thinking = false`, `T = 0`, `seed = 42`) across 3 prompts (`en_explain`, `ja_explain`, `code_impl`, Turn 1 `128 tok`) plus a stateful multi-turn follow-up (Turn 2 `64 tok`, exercising prefix cache / `FinalizeTurn` using each arm's own Turn 1 reply). `T2 Mean LCP (%)` is `mean(lcp_i / min(base_len_i, cand_len_i))` across the 3 Turn-2 prompts (`base_len_i = 41 / 48 / 64` tok, mean `51.0` tok).

| Arm | Topology / Wire Quant | T1 Mean LCP (tok / %) | T1 Per-Prompt LCP (`en` / `ja` / `code`, `/128`) | T1 Char Ratio | T1 Exact | T2 Mean LCP (tok / %) | `garbled` (T1+T2) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `single_strata_cuda` *(base)* | `Strata` CUDA `0..40` (`f32`) | `128.0` (`100.0%`) | `128` / `128` / `128` | `1.0000` | `3/3` | `51.0` (`100.0%`) | `0/6` |
| `single_llamacpp_cuda` *(ref)* | `llamacpp` CUDA `0..40` (`f32`) | `20.7` (`16.1%`) | `0` / `9` / `53` | `0.5245` | `0/3` | `12.0` (`19.6%`) | `0/6` |
| `pp_strata_llama_f32` | `Strata` CUDA `0..32` `HeadOutput` × `llamacpp` CPU `32..40` (`f32`) | `39.0` (`30.5%`) | `5` / `3` / `109` | `0.5419` | `0/3` | `15.3` (`26.5%`) | `0/6` |
| `pp_strata_llama_q8_0` | `Strata` CUDA `0..32` `HeadOutput` × `llamacpp` CPU `32..40` (`q8_0`) | `47.0` (`36.7%`) | `4` / `9` / **`128`** | `0.5931` | **`1/3`** | `15.0` (`25.7%`) | `0/6` |
| `ep_strata_llama_f32` | `Strata` CUDA `0..40` + `llamacpp` CPU EP (`f32`) | `38.0` (`29.7%`) | `4` / `0` / `110` | `0.4718` | `0/3` | `15.0` (`25.7%`) | `0/6` |
| `ep_strata_llama_q8_0` | `Strata` CUDA `0..40` + `llamacpp` CPU EP (`q8_0`) | `19.0` (`14.8%`) | `4` / `0` / `53` | `0.4157` | `0/3` | `18.7` (`31.7%`) | `0/6` |

#### Key Takeaways & Condition Notes
- **Wire quantization vs. backend noise floor**: PP wire `q8_0` (`Mean KLD = 8.60e-4`) is **~28.2× smaller** than switching the exact same `llama.cpp` engine from CUDA to CPU-only `8T` (`2.43e-2`). EP wire `q8_0` (`2.09e-2`, `batch = 1`) stays within that same-engine CUDA vs. CPU noise floor (`2.43e-2`, `batch = 512`; note the batch size difference).
- **Coherence & exact match**: All **36/36 turns** finished with `garbled = 0`. Mixed-engine `pp_strata_llama_q8_0` matched `single_strata_cuda` for **128/128** tokens on `code_impl` Turn 1, and all 6 arms produced valid log-sum-exp `top_k_softmax` implementations and answered the stateful Turn 2 follow-up correctly. One minor surface-form phrasing typo appeared in `pp_strata_llama_q8_0` `ja_explain` Turn 1, with no encoding corruption or repetition loops.
- **Remote EP coverage**: Both `ep_strata_llama_f32` and `ep_strata_llama_q8_0` offloaded **7,126 / 10,240 experts** (`69.6%`, `14.00 GiB`) across all **40/40 layers** to the loopback CPU `8T` worker.
- **`logprobs` availability**: Neither `accord-engine-strata` nor `accord-wire-c` C-ABI v4 / the Accord HTTP gateway (`/v1/chat/completions`) exposes per-token `logprobs` or `ppl` (with no maintenance promise to add `logprobs`), so KLD and `ΔPPL` could not be measured directly on `Strata`-headed arms.
- **Budget & window differences**: `single_llamacpp_cuda` used `max_window = 1` (`vram_budget = 10 GiB`, `--cpu-moe`, `8T`), whereas the `Strata`-headed arms used `max_window = 8` (`single_strata_cuda`: `vram_reserve = 2048 MiB`, `ram_budget = 6 GiB`; PP: `vram_reserve = 1728 MiB`, `ram_budget = 12 GiB`; EP: `vram_budget = 6 GiB`, `ram_budget = 4 GiB`).

---

## 8. Reproducing These Measurements

1. Pair your Host and Worker with `accord link open` and `accord link into` on a wired 1GbE LAN (avoid Wi-Fi for A/B comparisons due to wireless jitter).
2. Configure `[cluster]` / `[local]` / `[models.<name>]` / `[islands.<name>]` in `cluster.toml` (with `session_cache_ram = "0B"` to disable prompt caching during cold prefill runs), and verify the layout with `accord up --dry-run -c cluster.toml`.
3. Run the standalone MIT benchmark client [`tools/accord_bench.py`](../tools/accord_bench.py) against any running OpenAI-compatible `/v1/chat/completions` endpoint:

   ```bash
   # Standard default suite
   python tools/accord_bench.py --url http://127.0.0.1:8080 --model <model-id> --out-dir ./bench_out --suite default --bust-cache

   # Benchmark 2 (125B: extended real tokens, temperatures, and context depth ladder)
   python tools/accord_bench.py --url http://127.0.0.1:8080 --model <model-id> --out-dir ./bench_125b --pp-lengths 512,2048,8192 --tg-tokens 128 --real-tokens 600 --real-temps 0.0,0.7 --top-p 0.9 --depths 0,8192,24576,49152 --depth-tokens 256 --warmup 1 --repeats 3 --bust-cache
   ```

4. Optionally pass `--worker-mem-cmd "<command>"` to sample remote worker `RssAnon / RssFile / VmRSS / VmSwap / MemAvailable` alongside local host `OS_free` and `nvidia-smi` VRAM peaks.
5. Each run writes sanitized artifacts (`results.json`, `summary.md`, `entry.json`, `requests.jsonl`, `outputs.jsonl`, `argv.txt`) with private IPs, CGNAT IPs, home paths, hostnames, and Bearer tokens automatically redacted.

For single-machine baseline numbers to compare against before splitting a model, check upstream community references:
- `Strata`: `docs/COMMUNITY_BENCHMARKS.md` in `Niko1221/Strata`
- `llama.cpp`: GitHub Discussions in `ggml-org/llama.cpp`
- Community aggregator: `llamabench.ai`
