//! Subcommand action enums (`LinkAction`, `GroupAction`, `PluginAction`, `CacheAction`,
//! `ModelAction`, `DevAction`) for the `accord` CLI.
//!
//! Input: clap `#[derive(Subcommand)]` definitions re-exported through `crate::cli_args`.
//! Output: parsed action enum variants consumed by `main.rs` and `up_dispatch.rs`.
//! Invariants: CLI flags, aliases, value names, and help strings stay byte-identical;
//! no raw long-lived secret flags are permitted on `argv`.

use super::{CliSliceRole, parse_slice_role};
use clap::Subcommand;
use std::net::SocketAddr;
use std::path::PathBuf;

#[derive(Subcommand, Debug)]
pub enum LinkAction {
    /// Open pairing receiver displaying Host IP and session-fixed 8-char Pair Code (31-char alphabet).
    Open {
        /// Auto-accept new link requests with matching Pair Code (re-linking an existing island requires interactive confirmation without -y).
        #[arg(short = 'y', long = "yes")]
        yes: bool,
        /// Optional bind address override (default `0.0.0.0:30551`).
        #[arg(short = 'b', long)]
        bind: Option<SocketAddr>,
        /// Explicit cluster `.toml` config file override.
        #[arg(short = 'c', long)]
        config: Option<PathBuf>,
        /// Pairing window timeout in seconds (default `300`; `0` = no timeout).
        #[arg(long, default_value_t = 300)]
        timeout: u64,
        /// Legacy group option (hidden; pairing is 1:1).
        #[arg(short = 'g', long, hide = true)]
        group: Option<String>,
    },
    /// Connect into an open Host (retries until Host opens), pair 1:1, and stay in standby.
    #[command(alias = "join")]
    Into {
        /// Host IP or `host:port` (default port `30551`).
        target: String,
        /// 8-char Pair Code (31-char alphabet) shown on Host (prompts interactively if omitted).
        paircode: Option<String>,
        /// Legacy group option (hidden; pairing is 1:1).
        #[arg(short = 'g', long, hide = true)]
        group: Option<String>,
        /// Optional custom island ID (`[A-Za-z0-9_-]{1,64}`, no spaces).
        #[arg(long)]
        island: Option<String>,
        /// Local standby agent bind address.
        #[arg(short = 'b', long, default_value = "0.0.0.0:30550")]
        bind: SocketAddr,
        /// Optional fixed TCP port (`1..=65535`) for spawned stage workers (e.g. for USB `adb forward`).
        #[arg(long, value_name = "PORT", value_parser = clap::value_parser!(u16).range(1..=65535))]
        stage_port: Option<u16>,
        /// Optional fixed TCP port (`1..=65535`) for spawned Expert Fabric workers.
        #[arg(long, value_name = "PORT", value_parser = clap::value_parser!(u16).range(1..=65535))]
        expert_port: Option<u16>,
        /// Local directory for cached stage GGUF slices.
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Optional local engine plugin binary path override.
        #[arg(long)]
        engine: Option<PathBuf>,
        /// Maximum seconds to retry connecting before failing.
        #[arg(long, default_value_t = 180)]
        retry_secs: u64,
    },
    /// Leave a linked Host from this worker machine (local self-leave only; no remote RPC).
    #[command(alias = "leave")]
    Out {
        /// Specific `host_id` to leave (omit when linked to a single Host).
        host: Option<String>,
        /// Leave all linked Hosts and delete `agent_state.json`.
        #[arg(long)]
        all: bool,
        #[arg(long)]
        json: bool,
    },
    /// Remove paired island(s) from this Host roster and `cluster.toml` (local only; no remote RPC).
    #[command(alias = "remove")]
    Rm {
        /// Island ID or `#slot` to remove from this Host (required unless `--all` is set).
        island: Option<String>,
        /// Explicit cluster `.toml` config override.
        #[arg(short = 'c', long)]
        config: Option<PathBuf>,
        /// Remove all paired remote islands from this Host roster.
        #[arg(long)]
        all: bool,
        #[arg(long)]
        json: bool,
    },
    /// List paired Host islands and local Worker linked Hosts.
    #[command(alias = "list")]
    Ls {
        /// Legacy group filter (hidden).
        #[arg(short = 'g', long, hide = true)]
        group: Option<String>,
        /// Explicit cluster `.toml` config override.
        #[arg(short = 'c', long)]
        config: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
pub enum GroupAction {
    /// List configured `[groups.<name>]` lineups and mark the active default group.
    #[command(alias = "list")]
    Ls {
        #[arg(short = 'c', long)]
        config: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Create or update `[groups.<name>]` using island IDs, `#slot` selectors, or `local`.
    Set {
        /// Group name (`[A-Za-z0-9_-]+`; `"all"` is reserved).
        name: String,
        /// Island IDs, `#slot` selectors, or `local` (Host-only).
        #[arg(required = true)]
        islands: Vec<String>,
        #[arg(short = 'c', long)]
        config: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Switch `[cluster].active_group` to `<name>` (or `"all"` to use all paired islands).
    Use {
        /// Group name or `"all"`.
        name: String,
        #[arg(short = 'c', long)]
        config: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Remove `[groups.<name>]` from `cluster.toml`.
    #[command(alias = "remove")]
    Rm {
        /// Group name to remove.
        name: String,
        #[arg(short = 'c', long)]
        config: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
pub enum PluginAction {
    /// List trusted plugin directories and discovered `accord-engine-*` plugins.
    #[command(alias = "list")]
    Ls {
        #[arg(long)]
        json: bool,
    },
    /// Install an `accord-engine-*` plugin binary into `<ACCORD_HOME>/plugins/`.
    Add {
        /// Path to the engine plugin executable to install.
        path: PathBuf,
        /// Optional target plugin name (`accord-engine-<name>` or `<name>`).
        #[arg(short = 'n', long)]
        name: Option<String>,
        /// Overwrite an existing plugin with the same name.
        #[arg(short = 'f', long)]
        force: bool,
    },
    /// Remove an installed plugin from `<ACCORD_HOME>/plugins/`.
    #[command(alias = "remove")]
    Rm {
        /// Installed plugin name (`accord-engine-<name>` or `<name>`).
        name: String,
    },
}

#[derive(Subcommand, Debug)]
pub enum CacheAction {
    /// List cached stage slices and temporary upload files inside `<ACCORD_HOME>/cache/`.
    #[command(alias = "list")]
    Ls {
        #[arg(long)]
        json: bool,
    },
    /// Remove stale stage slices and temp leftovers inside `<ACCORD_HOME>/cache/`.
    Prune {
        /// Delete cached slices older than this duration (e.g. `7d`, `24h`, `30m`; default `7d`).
        #[arg(long = "older-than", value_name = "DURATION")]
        older_than: Option<String>,
        /// Delete all cached slices inside `<ACCORD_HOME>/cache/` regardless of age.
        #[arg(long)]
        all: bool,
        /// Show what would be removed without deleting anything.
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
pub enum ModelAction {
    /// List registered `[models.<name>]` entries with architecture and plugin compatibility.
    #[command(alias = "list")]
    Ls {
        #[arg(short = 'c', long)]
        config: Option<PathBuf>,
        #[arg(short = 'g', long)]
        group: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Register a GGUF model alias in `<ACCORD_HOME>/local.toml`.
    Add {
        /// Model alias (`[A-Za-z0-9_-]{1,64}`).
        alias: String,
        /// Path to the complete `.gguf` file (or first shard).
        path: PathBuf,
        /// Optional companion draft model `.gguf`.
        #[arg(short = 'd', long)]
        draft: Option<PathBuf>,
        /// Optional multimodal projector (`mmproj`) `.gguf`.
        #[arg(long)]
        mmproj: Option<PathBuf>,
        /// Set this alias as `default_model` in `local.toml`.
        #[arg(long = "default")]
        set_default: bool,
        /// Overwrite an existing model alias with the same name.
        #[arg(short = 'f', long)]
        force: bool,
        #[arg(long)]
        json: bool,
    },
    /// Remove a registered model alias from `<ACCORD_HOME>/local.toml` (never deletes GGUF files).
    #[command(alias = "remove")]
    Rm {
        /// Registered model alias to remove.
        alias: String,
        #[arg(long)]
        json: bool,
    },
    /// Set `default_model` in `<ACCORD_HOME>/local.toml` to a registered alias.
    Default {
        /// Registered model alias to make the default.
        alias: String,
        #[arg(long)]
        json: bool,
    },
    /// Inspect a GGUF model (or first shard) and report head, dictionary, and per-layer footprints.
    Inspect {
        model: PathBuf,
        #[arg(long)]
        sha256: bool,
        #[arg(long = "expect-sha256", action = clap::ArgAction::Append)]
        expect_sha256: Vec<String>,
        #[arg(long)]
        json: bool,
    },
    /// Estimate contiguous layer assignments across islands/units (offline estimate).
    Plan {
        #[arg(short = 'm', long)]
        model: PathBuf,
        #[arg(short = 'c', long)]
        config: Option<PathBuf>,
        #[arg(short = 'g', long)]
        group: Option<String>,
        #[arg(long, default_value = "16MiB")]
        kv_per_layer: String,
        #[arg(long, default_value = "256MiB")]
        scratch_bytes: String,
        #[arg(long)]
        json: bool,
    },
    /// Slice a contiguous layer range `[first_layer..end_layer)` into a standalone GGUF v3 file.
    Slice {
        #[arg(short = 'm', long)]
        model: PathBuf,
        #[arg(long)]
        first_layer: usize,
        #[arg(long)]
        end_layer: usize,
        #[arg(long, value_parser = parse_slice_role)]
        role: CliSliceRole,
        #[arg(short = 'o', long)]
        out: PathBuf,
        #[arg(long)]
        overwrite: bool,
    },
}

#[derive(Subcommand, Debug)]
pub enum DevAction {
    /// Manual `--manifest` / `--stage` coordinator harness (testing & debugging only).
    Up {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        manifest: Option<PathBuf>,
        #[arg(long = "stage", action = clap::ArgAction::Append)]
        stages: Vec<String>,
        #[arg(long = "stage-secret-file", action = clap::ArgAction::Append)]
        stage_secret_files: Vec<String>,
        #[arg(long, default_value = "127.0.0.1:8080")]
        bind: SocketAddr,
        #[arg(long)]
        api_key_from: Option<String>,
        #[arg(long)]
        secret_file: Option<PathBuf>,
        #[arg(long)]
        secret_env: Option<String>,
        #[arg(long)]
        secret_stdin: bool,
        #[arg(long)]
        trace: bool,
        #[arg(long)]
        dry_run: bool,
    },
    /// Direct subprocess `--engine-arg` supervisor harness (testing & debugging only).
    Agent {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        island: Option<String>,
        #[arg(long, default_value = "127.0.0.1:30550")]
        bind: SocketAddr,
        #[arg(long)]
        engine_bin: Option<PathBuf>,
        #[arg(long = "engine-arg", action = clap::ArgAction::Append, allow_hyphen_values = true)]
        engine_args: Vec<String>,
        #[arg(long)]
        secret_file: Option<PathBuf>,
        #[arg(long)]
        secret_env: Option<String>,
        #[arg(long)]
        secret_stdin: bool,
        #[arg(long)]
        dry_run: bool,
    },
}
