//! `accord` CLI binary entrypoint.
//!
//! Role: delegates directly to `accord_cli::run_cli()` so all command-line logic lives in the
//! shared `accord_cli` library crate without duplicate compilation.
//! Inputs: process command-line arguments and environment.
//! Outputs: process exit status via `anyhow::Result<()>`.
//! Invariants: behavior is 100% identical to the single-crate CLI binary.

fn main() -> anyhow::Result<()> {
    accord_cli::run_cli()
}
