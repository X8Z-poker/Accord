# AGENTS.md — Accord

This repository contains the **MIT-licensed `Accord` core coordinator** (`v0.6.0`, `ACRD v1 (0.6 profile)`, C-ABI v4). For full contribution policy, PR review boundaries, and security reporting, see [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## 1. Code Structure and Boundaries

- **Modular `.rs` size limits**: Keep non-test lines (before `#[cfg(test)]`) at `<= 500` (soft cap, enforced by `tools/check_boundaries.py --strict-stale` unless explicitly grandfathered) and `<= 800` (hard cap). Split larger files into focused submodules.
- **Module headers**: Start each Rust module with a brief `//!` doc block (5–10 lines) stating its role, inputs, outputs, and invariants.
- **Engine neutrality**: Keep inference-engine-specific logic and vendor/GPU kernels out of core. External engines live in separate repositories and run as separate processes over `ACRD` (`tcp://`, experimental local `shm://`) (except iOS, which links statically in-process).

## 2. Protocol, C-ABI, and Dependencies

- **Unified C-ABI v4**: `accord-wire-c` maintains `ACRD_CABI_VERSION = 4` with 9 symbols (`acrd_cabi_version`, `acrd_serve_stage_tcp`, `acrd_serve_expert_tcp`, `acrd_expert_client_{connect,destroy,assign,load,eval_begin,eval_finish}`) and forward-compatible `abi_version` / `struct_size` structs. Do not leave duplicate versions or temporary compatibility shims.
- **Wire specs and feature isolation**: Follow [docs/ACRD_WIRE_SPEC.md](docs/ACRD_WIRE_SPEC.md) and [docs/rfcs/ACRD_0_6_0_SPEC.md](docs/rfcs/ACRD_0_6_0_SPEC.md). Keep `accord-wire` building and testing cleanly with `--no-default-features` as an engine-neutral inference bus.
- **Minimal dependencies**: Do not add new external crates without prior discussion and approval in an Issue. Stay offline-buildable with Rust `std`, OS FFI, and existing workspace crates (`anyhow`, `clap`, `half`, `serde`, `serde_json`).

## 3. License, Hygiene, and Docs

- **MIT license boundary**: Do not copy source code, headers, shaders, or test assets from non-MIT projects into this repository.
- **Network and path hygiene**: Never include RFC 1918 LAN IPs (`10/8`, `172.16/12`, `192.168/16`), personal home paths, or secrets in code, tests, examples, docs, or commits. Use `127.0.0.1` or RFC 5737 `TEST-NET` (`192.0.2.x`, `198.51.100.x`, `203.0.113.x`).
- **Plain, factual docs**: Use short sentences and plain wording. Always pair performance or memory numbers with measurement conditions and never report unmeasured claims.
- **Commits**: Use Conventional Commits (`<type>(<scope>): <short plain English summary>`), with one logical change per commit.

## 4. Verification

Run after changes, keeping build outputs outside the repository tree (e.g., via `CARGO_TARGET_DIR`; run `cargo fetch` once online on a fresh machine to populate the local Cargo cache before `--offline` runs):

```bash
cargo test --offline --workspace
cargo test --offline -p accord-wire --no-default-features
python tools/check_style.py
python -B tools/check_boundaries.py --strict-stale
```
