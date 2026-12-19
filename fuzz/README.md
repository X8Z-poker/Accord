# Accord Fuzzing

This directory holds standalone `cargo-fuzz` targets for the three core parser crates in Accord.
`fuzz/Cargo.toml` defines an empty `[workspace]` table so it stays isolated from the main workspace build.

## Targets

| Target | Crate | What it exercises |
|---|---|---|
| `wire_decode` | `accord-wire` | Frame headers, unauthenticated pairing frames, handshake messages, agent RPC payloads, `ReadyAck`, activation messages, `StageOutputStepReq` and `StageOutputStepRsp`, leader chat prepare, Expert Fabric (`op = 24..=27`), tap and aux sidebands, control messages, and `decode_rows`. |
| `gguf_header` | `accord-gguf` | `parse_shard_header`, `sha256_bytes`, metadata key and tensor name validators, alignment checks, and tensor size math. |
| `config_parse` | `accord-config` | `ClusterConfig::parse_accord_toml`, `LocalConfig::parse_toml`, `ClusterConfig::from_json_str`, semantic validation, byte budgets, and layer ranges. |

## Running with `cargo-fuzz` (Linux or WSL)

`libfuzzer-sys` requires LLVM sanitizer instrumentation and a nightly Rust toolchain.
Run these commands from the repository root on Linux or inside WSL:

```bash
rustup toolchain install nightly
cargo install cargo-fuzz

cargo +nightly fuzz run wire_decode -- -max_total_time=60
cargo +nightly fuzz run gguf_header -- -max_total_time=60
cargo +nightly fuzz run config_parse -- -max_total_time=60
```

To inspect available targets or limit input size:

```bash
cargo +nightly fuzz list
cargo +nightly fuzz run wire_decode -- -max_len=4096 -runs=100000
```

## Deterministic smoke tests on every OS

Windows, Linux, and macOS all run fast, zero-dependency deterministic mutation smoke tests during normal test runs:

```bash
cargo test --workspace
```

You can also run each smoke suite directly:

```bash
cargo test -p accord-wire --test fuzz_smoke
cargo test -p accord-wire --no-default-features --test fuzz_smoke
cargo test -p accord-gguf --test fuzz_smoke
cargo test -p accord-config --test fuzz_smoke
```
