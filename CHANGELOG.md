# Changelog

All notable changes to Accord are documented in this file.

## [0.6.0] - 2026-12-19

First public MIT release of Accord.

### Added

- **`ACRD v1 (0.6 profile)` wire protocol**: Standardized `TailOutput` (`StageOutputStep`, `op = 23`) and same-process `HeadOutput` (`--output-owner head`) across pipeline stages (`op = 1..=16, 23, 255`).
- **Unified C-ABI v4 (`accord-wire-c`)**: Consolidated 9-symbol C ABI (`ACRD_CABI_VERSION = 4`: `acrd_cabi_version`, `acrd_serve_stage_tcp`, `acrd_serve_expert_tcp`, and `acrd_expert_client_{connect,destroy,assign,load,eval_begin,eval_finish}`).
- **Expert Fabric (EP)**: Horizontal Mixture-of-Experts execution over `op = 24..=27` (`ExpertHello`, `ExpertAssign`, `ExpertLoad`, `ExpertEval`).
- **4-repository MIT plugin architecture**: Engine-agnostic `Accord` core paired with external MIT engine plugins (`accord-engine-llamacpp`, `accord-engine-strata`, `accord-engine-experimental-mobile`).
- **OpenAI-compatible HTTP/SSE gateway**: Built-in `/v1/chat/completions`, `/v1/responses`, `/v1/models`, and `/health` endpoints plus a static built-in Chat UI (`GET /`), with mandatory Bearer auth (`--api-key-from` or `ACCORD_API_KEY`) on non-loopback binds.
- **Engine-neutral mobile worker apps**: Android (`mobile/android`, bundling `accord` and compatible ACRD engine executables launched as child processes) and iOS/iPadOS (`mobile/ios`, statically linking `libaccord_ios_agent.a` and compatible Metal engine archives in-process).
- **Standalone benchmark suite**: MIT-licensed `tools/accord_bench.py` client for standardized prefill, decode, depth, and sanity measurements.

### Fixed

- **Gateway request bounds and reasoning streams**: Rejects `max_tokens = 0` / `max_output_tokens = 0`, clamps `max_output` to remaining context capacity, returns `context_length_exceeded` when prompt tokens exceed context limits, and handles initial `open_reasoning_close_tag` streaming/non-streaming output parsing cleanly when thinking is enabled.
- **Host planning and prefix checkpoints**: Prioritizes explicit `[islands.<name>].address` entries in `cluster.toml` over stale keystore addresses, caps `PrefixCheckpointIndex` at `256` entries (`DEFAULT_MAX_CHECKPOINTS`), and enables recurrent rollback on non-output pipeline stages for speculative PP.
