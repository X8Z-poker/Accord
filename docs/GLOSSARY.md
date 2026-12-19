# Glossary

Accord separates **topology** (which devices and resources exist) from **roles** (who coordinates and who computes).

```text
Topology: group (set) -> island (1 device) -> unit (VRAM / RAM / cache)
Key:      link = 1:1 trust, Host to each island (kept across groups)
Role:     Host = coordinator island / Worker = compute side
```

## Topology and Keys

| Term | Meaning |
| --- | --- |
| **group** | A combination of paired `island` devices. Select one with `accord up -g <name>`. |
| **island** | A single device participating in the cluster (called a `node` in other tools). Defined under `[islands.<id>]` in `cluster.toml`. |
| **unit** | A memory or compute resource belonging to one `island` (for example, `gpu1_vram`, `sys_ram`, or `nvme_c`). |
| **leader** | The primary compute target in `[cluster].leader`, written as `<island>.<compute>` (for example, `rtx_box.gpu1`). |
| **tier** | Priority tier on `[islands.<id>]` used by the planner; lower tiers fill first. |
| **unit naming (`_vram`, `by`)** | GPU VRAM units are named `<compute>_vram` (such as `gpu1_vram`), while RAM and cache units use `by = "<compute>"` to link that memory pool to a compute target. |
| **`free:<N>%` (`budget`)** | Percentage of **currently free** RAM (for example, `free:65%` allocates up to 65% of currently free RAM, leaving the rest for the OS and other apps). |
| **cache unit keys (`cache_dir`, `max`)** | Configuration keys on a cache `unit` (such as `nvme_c`): `cache_dir` overrides the cache directory (defaulting to `<ACCORD_HOME>/cache`), and `max` caps total disk cache usage (for example, `"80GiB"`). |
| **link** | A 1:1 authenticated pairing relationship (key) between the `Host` and one `island`. Created with `accord link open` / `into`; the standby agent listens via `accord link`. |
| **slot** | The index number of a paired `island` (such as `#1`), or the exclusive execution slot of a standby agent (the `BUSY` lock applies per slot). |

## Roles and Parallelism

| Term | Meaning |
| --- | --- |
| **Host / Worker** | Runtime **roles** during inference. The **Host** is the coordinating `island` that opens the HTTP gateway (`[cluster].host`). A **Worker** performs compute on the Host's behalf (launched by the standby `accord link` agent). |
| **PP (Stage PP)** | Pipeline parallelism. Splits contiguous model layers (for example, `0..32` and `32..40`) across multiple `island` devices and runs them one stage at a time. |
| **EP (Expert Fabric)** | Expert parallelism. Keeps shared MoE layers on the main GPU and offloads less-used experts to RAM on another `island` marked with `role = "expert"`. |
| **Head / Stage / Tail** | **Positions along a PP pipeline** when layers are split. **Head** (Stage 0) is first, **Stage** is a middle segment (or the final stage when `HeadOutput` is used, since it carries no output head), and **Tail** is the final stage holding the output head under `TailOutput`. |
| **HeadOutput / TailOutput** | Controls where the output head (`output.weight`), sampling, and drafter live. **HeadOutput** keeps them in Stage 0 on the Host; **TailOutput** places them on the final stage. |

## Metrics

| Term | Meaning |
| --- | --- |
| **TTFT / TTFOT** | **TTFT** is the time from prompt input to the first token. **TTFOT** is the time to the first visible token, excluding reasoning tokens (`reasoning_content`). |
| **min OS_free** | The lowest free OS memory recorded during a measurement. Approaching zero risks swapping or process termination. |
| **RssAnon / RssFile** | Resident memory breakdown from Linux `/proc/<pid>/status`. **RssAnon** is anonymous memory such as the heap; **RssFile** is memory backed by `mmap`-mapped files. |
| **VmSwap** | Swapped-out private anonymous memory of a process on Linux (includes in-memory swap such as zram; excludes shared-memory swap). Expected to remain `0` during inference. |
| **file_rd** | Disk read count during steady-state inference (reported by engine or OS counters). Under EP, a value above `0` indicates possible spillover/overflow; when read from generic OS disk-read counters alone, the exact read target cannot be uniquely identified without confirming. |
