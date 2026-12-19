# Contributing to Accord

Thank you for your interest in improving **Accord**! Please read the architecture philosophy, boundaries, and safety policies below before opening an issue or pull request.

## 0. Core Plugin Philosophy (`v0.6.0`, `ACRD v1 (0.6 profile)`)

- **Accord Core (MIT)** owns the generic, hardware-agnostic orchestration layer: `[islands]` topology and budget planning, constant-RAM GGUF slicing, `ACRD v1 (0.6 profile)` binary wire framing ([`docs/ACRD_WIRE_SPEC.md`](docs/ACRD_WIRE_SPEC.md) / [`docs/ACRD_WIRE_SPEC.ja.md`](docs/ACRD_WIRE_SPEC.ja.md), [`docs/rfcs/ACRD_0_6_0_SPEC.md`](docs/rfcs/ACRD_0_6_0_SPEC.md) / [`docs/rfcs/ACRD_0_6_0_SPEC.ja.md`](docs/rfcs/ACRD_0_6_0_SPEC.ja.md)) covering both Stage PP (`op = 1..=16, 23, 255`; `17..=22` reserved) and Expert Fabric EP (`op = 24..=27`), the unified 9-symbol C-ABI v4 (`accord-wire-c`), process supervision, and the OpenAI-compatible HTTP/SSE gateway.
- **External Engine Plugins (Independent Repos & Licenses)**: Hardware-tuned inference engines live in separate repositories and speak `ACRD v1 (0.6 profile)` rather than embedding engine kernels into Accord core. Existing plugins include:
  - **MIT**: `accord-engine-llamacpp` (general-purpose `llama.cpp` CUDA/Vulkan/Metal/HIP/Hexagon/CPU wrapper for both Stage PP and `--accord-expert-worker`), `accord-engine-strata` (`Niko1221/Strata` CUDA/HIP wrapper), and `accord-engine-experimental-mobile` (mobile-focused experimental `llama.cpp` fork).
  - Future or community plugins (including third-party plugins under separate licenses in independent repositories) can link `accord-wire-c` directly. Start with the [Plugin Developer Guide](docs/PLUGIN_DEV_GUIDE.md) ([日本語](docs/PLUGIN_DEV_GUIDE.ja.md)).
- **Heterogeneous Clusters by Design**: Clusters can mix different engine plugins across islands or compute units declaratively via `[local].engine` in `local.toml` or `[islands.<id>].engine` in `cluster.toml` (falling back to auto-discovery or `accord link --engine`). Keep Accord core strictly engine-agnostic so every compliant `ACRD v1 (0.6 profile)` plugin interoperates cleanly.

## 1. Issue-First Workflow

- **Open an Issue first** (except security vulnerabilities — report privately via [SECURITY.md](SECURITY.md)) before writing a PR, especially for new features, protocol changes, or planner adjustments.
- Because the maintainer cannot manually read/write code or perform manual low-level security audits, small, well-scoped, well-tested changes with clear verification logs are strongly preferred.

## 2. Safe PR & CI Boundaries

- **No untrusted local execution**: Unreviewed PRs are **never** executed on the maintainer's daily workstation.
- **Isolated CI & release boundary**: Pull requests are verified by [`.github/workflows/ci.yml`](.github/workflows/ci.yml) with `permissions: contents: read` and **zero secrets** (no write tokens, no access to release jobs). MIT-licensed release binaries are built exclusively on pushed `v*` tags via [`.github/workflows/release.yml`](.github/workflows/release.yml).
- **Held review areas**: PRs modifying **authentication/cryptography**, **release/distribution pipelines**, or **license boundaries** are held for explicit manual/multi-agent review before merging. See [`SECURITY.md`](SECURITY.md) for the security model and vulnerability reporting policy.

## 3. Code, Dependency, and Confidentiality Rules

1. **Zero new external crate dependencies** in `Cargo.toml` / `Cargo.lock` without prior discussion and approval in an Issue. The workspace must remain offline-buildable (`cargo test --offline`) using only existing workspace crates (`anyhow`, `clap`, `half`, `serde`, `serde_json`) and Rust `std` / OS FFI.
2. **Modular file size limit**: Every `.rs` source file must stay **`<= 500` non-test lines** soft cap (enforced by `tools/check_boundaries.py --strict-stale` unless explicitly grandfathered), with a hard cap of **`<= 800` non-test lines** (lines before `#[cfg(test)]`).
3. **Zero sensitive or proprietary leaks**:
   - Never commit RFC 1918 private LAN IP addresses — always use RFC 5737 `TEST-NET` (`192.0.2.x`) or loopback (`127.0.0.1`).
   - Never commit personal user home paths, tokens, or secrets.
   - Keep `Accord` core hardware-agnostic (place vendor- or device-specific backends in external engine plugins).
4. **Strict MIT license boundary**:
   - `Accord` core is **MIT-licensed**. Do **not** copy source code, headers, shaders, or test assets from non-MIT upstream inference engines (such as GPL/AGPL or source-available / custom non-MIT code) into this repository. External engine plugins live in separate repositories communicating over the `ACRD v1 (0.6 profile)` subprocess protocol (except iOS, which links statically in-process).
5. **No automatic OS mutation**:
   - Do not add code that modifies user OS settings (Windows QuickEdit, power plans, registry, firewall rules, VPN configs). Document minimal OS setup essentials in `docs/AI_SETUP.md` instead. Share device-specific tuning reports, workarounds, and hardware notes in GitHub Discussions (or the community benchmark repository) rather than adding per-hardware entries to core docs.

## 4. Required Verification Checklist

Before submitting a PR, keep build outputs outside the repository tree (e.g., via `CARGO_TARGET_DIR`) and run (note: run `cargo fetch` once online on a fresh machine to populate the local Cargo cache before running `--offline` tests):

```bash
python tools/check_style.py
python -B tools/check_boundaries.py --strict-stale
cargo test --offline --workspace
cargo test --offline -p accord-wire --no-default-features
```

In your PR description, report every check honestly as **`Passed`**, **`Failed`**, or **`Not run`** (never omit untested areas or extrapolate loopback results to multi-PC hardware). If reporting performance numbers, always separate **TTFT (Prefill)**, **Decode step interval**, **accepted tokens/window** (when applicable), **actual wire bytes (including taps, when applicable)**, and **peak RAM/VRAM**.
