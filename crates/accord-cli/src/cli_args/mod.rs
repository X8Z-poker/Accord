//! Strict CLI argument definitions for `accord` (core user commands plus hidden `dev` harness).
//!
//! Security rule: NO raw long-lived secret flags (`--secret`, `--api-key`, `--token`) exist on `argv`.
//! Long-lived secrets are accepted exclusively via `--api-key-from file:<path>|env:<VAR>|stdin`
//! or automatic `0600` keystore pairing.

use accord_wire::AgentLogRole;
use anyhow::{Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use std::net::SocketAddr;
use std::path::PathBuf;

mod actions;
pub use actions::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum OutputOwnerMode {
    /// Automatically choose `head` when `N >= 2`, Stage 0 runs on Host with `head_output: true`,
    /// and the final stage is remote; otherwise `tail`.
    #[default]
    Auto,
    /// Traditional `TailOutput`: final stage (`N-1`) owns output head and drafter.
    Tail,
    /// U-turn `HeadOutput`: Stage 0 owns output head and drafter (`--head-output`),
    /// while Stage `1..N-1` run as pure transformer layers (`--role stage`).
    Head,
}

/// Strictly parse `--output-owner` / config `output_owner` (`auto`, `tail`, `head`).
pub fn parse_output_owner_mode(raw: &str) -> Result<OutputOwnerMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(OutputOwnerMode::Auto),
        "tail" | "tail-output" | "tail_output" => Ok(OutputOwnerMode::Tail),
        "head" | "head-output" | "head_output" => Ok(OutputOwnerMode::Head),
        other => bail!("invalid output_owner {other:?}; expected one of: auto, tail, head"),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum CliSliceRole {
    /// Leader prefix stage (`0..end_layer`): keeps embeddings, output head, tokenizer, and layers `0..end_layer`.
    Head,
    /// Intermediate worker stage (`first_layer..end_layer`): keeps only transformer layers in `[first_layer..end_layer)`.
    Stage,
    /// Final `TailOutput` worker stage (`first_layer..n_layers`): keeps output head, MTP, tokenizer, and `[first_layer..n_layers)` while stripping Head-only dictionaries.
    Tail,
    /// Alias for `Tail` (`tail-output`).
    TailOutput,
}

/// Strictly parse `--role` without silently defaulting typos or unknown strings.
pub fn parse_slice_role(raw: &str) -> Result<CliSliceRole> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "head" => Ok(CliSliceRole::Head),
        "stage" => Ok(CliSliceRole::Stage),
        "tail" => Ok(CliSliceRole::Tail),
        "tail-output" | "tail_output" => Ok(CliSliceRole::TailOutput),
        other => bail!("invalid --role {other:?}; expected one of: head, stage, tail, tail-output"),
    }
}

/// Strictly parse `accord logs --role` via `AgentLogRole::from_str`.
pub fn parse_agent_log_role(raw: &str) -> Result<AgentLogRole> {
    raw.parse::<AgentLogRole>()
}

#[derive(Parser, Debug)]
#[command(
    name = "accord",
    version,
    about = "Heterogeneous distributed inference coordinator, planner, GGUF slicer, and gateway"
)]
pub struct Cli {
    #[command(subcommand)]
    pub cmd: Option<Command>,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Configure local machine tuning (`local.toml`), models, and default group interactively.
    Setup {
        /// Group name to initialize (`<ACCORD_HOME>/groups/<group>.toml`).
        #[arg(short = 'g', long, default_value = "default")]
        group: String,
        /// Skip interactive prompts and write detected defaults directly.
        #[arg(long)]
        non_interactive: bool,
        /// Overwrite an existing group configuration file.
        #[arg(long)]
        force: bool,
    },
    /// Pair devices 1:1 (`open` / `into`), run worker standby, list (`ls`), leave (`out`), or remove (`rm`).
    Link {
        #[command(subcommand)]
        action: Option<LinkAction>,
        /// Open continuous pairing receiver (shorthand for `accord link open`).
        #[arg(short = 'o', long = "open")]
        open: bool,
        /// Connect into an open Host at `<ip[:port]>` (shorthand for `accord link into <ip>`).
        #[arg(short = 'i', long = "into", value_name = "HOST_IP")]
        into_host: Option<String>,
        /// Auto-accept matching Pair Code requests when used with `-o`.
        #[arg(short = 'y', long = "yes")]
        yes: bool,
        /// Legacy group option (hidden; pairing is 1:1 and groups are managed with `accord group`).
        #[arg(short = 'g', long, hide = true)]
        group: Option<String>,
        /// Standby agent bind address (default `0.0.0.0:30550`).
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
        /// Fail instead of opening interactive menu when unpaired.
        #[arg(long)]
        non_interactive: bool,
    },
    /// Manage named island groups in `cluster.toml` (`ls`, `set`, `use`, `rm`).
    Group {
        #[command(subcommand)]
        action: Option<GroupAction>,
        /// Explicit cluster `.toml` config file override.
        #[arg(short = 'c', long)]
        config: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Launch the Host coordinator, auto-slice/stream stages, and serve OpenAI HTTP/SSE + Chat UI.
    #[command(alias = "start")]
    Up(Box<UpCliArgs>),
    /// Stop local `accord up` and release remote workers (`--all` also stops standby agents).
    #[command(alias = "stop")]
    Down {
        /// Group name to target (defaults to active `up` group or `"default"`).
        #[arg(short = 'g', long)]
        group: Option<String>,
        /// Explicit cluster `.toml` config file override.
        #[arg(short = 'c', long)]
        config: Option<PathBuf>,
        /// Also shut down local and remote `accord link` standby agents.
        #[arg(long, alias = "agents")]
        all: bool,
        /// Stop local processes only without contacting remote islands.
        #[arg(long)]
        local: bool,
        /// Per-peer RPC timeout in milliseconds.
        #[arg(long, default_value_t = 3000)]
        timeout_ms: u64,
        #[arg(long)]
        json: bool,
    },
    /// Pause the running local `accord up` gateway and release idle workers.
    Pause {
        #[arg(long)]
        json: bool,
    },
    /// Resume a paused local `accord up` gateway.
    Resume {
        #[arg(long)]
        json: bool,
    },
    /// Show local hardware, `[local]` settings, trusted plugins, and `#N Hostname (IP)` peer status.
    Status {
        #[arg(short = 'c', long)]
        config: Option<PathBuf>,
        #[arg(short = 'g', long)]
        group: Option<String>,
        /// Show local machine hardware and plugins only (skip remote TCP checks).
        #[arg(long)]
        local: bool,
        /// Expand per-island VRAM / RAM / cache unit budgets and live free memory.
        #[arg(short = 'u', long = "units")]
        units: bool,
        /// Probe paired online peers and check ACRD protocol / CLI / engine plugin versions.
        #[arg(short = 'v', long = "versions")]
        versions: bool,
        /// Show local active `up` / `link` service state and keystore pairing summary.
        #[arg(short = 's', long = "service")]
        service: bool,
        /// Fetch on-demand hardware/runtime telemetry from local Host and paired remote islands.
        #[arg(short = 't', long = "telemetry")]
        telemetry: bool,
        /// Expand all sections (`-u`, `-v`, and `-s`).
        #[arg(short = 'a', long = "all")]
        all: bool,
        /// Continuously refresh status until interrupted (`--json` emits NDJSON).
        #[arg(short = 'w', long = "watch")]
        watch: bool,
        /// Watch refresh interval in milliseconds (default `2000`).
        #[arg(long, default_value_t = 2000)]
        interval_ms: u64,
        /// Peer TCP connect timeout in milliseconds (cold remote probes allow >= 8000 ms read headroom by default).
        #[arg(long, default_value_t = 2000)]
        timeout_ms: u64,
        #[arg(long)]
        json: bool,
    },
    /// Show active `accord up` model, stage layer split, idle-unload countdown, and standby agent.
    Ps {
        #[arg(long)]
        json: bool,
    },
    /// Pull bounded agent/worker logs from one paired island or all islands (`--all`).
    Logs {
        /// Paired island ID or `#slot` to query (required unless `--all` is passed).
        #[arg(value_name = "ISLAND", required_unless_present = "all", conflicts_with = "all")]
        island: Option<String>,
        /// Collect logs from all paired remote islands in parallel.
        #[arg(long)]
        all: bool,
        /// Log stream role filter (`all`, `agent`, `stage`, `expert`).
        #[arg(long, default_value = "all", value_name = "ROLE", value_parser = parse_agent_log_role)]
        role: AgentLogRole,
        /// Maximum trailing lines to fetch per island (default `100`, capped at `500`).
        #[arg(long, default_value_t = 100, value_name = "N")]
        tail: u32,
        /// Continuously poll for new log lines every 500 ms until `Ctrl+C`.
        #[arg(short = 'f', long = "follow")]
        follow: bool,
        /// Save per-island logs into `<DIR>/<island>.log` (`.json` with `--json`, `.jsonl` with `--follow --json`).
        #[arg(short = 'o', long = "out", value_name = "DIR")]
        out: Option<PathBuf>,
        /// Explicit cluster `.toml` config file override (for address metadata).
        #[arg(short = 'c', long)]
        config: Option<PathBuf>,
        /// Peer RPC timeout in milliseconds (default `2000`).
        #[arg(long, default_value_t = 2000)]
        timeout_ms: u64,
        /// Emit structured JSON output (or NDJSON updates with `--follow`).
        #[arg(long)]
        json: bool,
    },
    /// Manage external `accord-engine-*` inference engine plugins (`ls`, `add`, `rm`).
    Plugin {
        #[command(subcommand)]
        action: PluginAction,
    },
    /// Inspect or prune cached stage slices inside `<ACCORD_HOME>/cache/` (`ls`, `prune`).
    Cache {
        #[command(subcommand)]
        action: CacheAction,
    },
    /// Run unified diagnostics on `local.toml`, cluster config, plugins, models, and cache safety.
    Doctor {
        #[arg(short = 'c', long)]
        config: Option<PathBuf>,
        #[arg(short = 'g', long)]
        group: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Manage and inspect GGUF models (`ls`, `add`, `rm`, `default`, `inspect`, `plan`, `slice`).
    Model {
        #[command(subcommand)]
        action: ModelAction,
    },
    /// Hidden low-level developer harness for manual manifest/stage debugging and E2E tests.
    #[command(hide = true)]
    Dev {
        #[command(subcommand)]
        action: DevAction,
    },
}

/// Boxed CLI arguments for `accord up` to keep `Command` enum stack frames compact in debug builds.
#[derive(Args, Debug)]
pub struct UpCliArgs {
    /// Model alias from `[models.<name>]` or direct `.gguf` path (defaults to `default_model`).
    #[arg(value_name = "MODEL", help_heading = "Model")]
    pub model_pos: Option<String>,
    /// Explicit model alias or `.gguf` path (alternative to positional `[MODEL]`).
    #[arg(short = 'm', long = "model", help_heading = "Model")]
    pub model_flag: Option<String>,
    /// Explicit companion draft model `.gguf` (DFlash2 or external MTP).
    #[arg(short = 'd', long, help_heading = "Model")]
    pub draft_model: Option<PathBuf>,
    /// Speculative drafter mode (`auto`, `dflash2`, `mtp`, `none`).
    #[arg(long, value_name = "MODE", help_heading = "Model")]
    pub drafter: Option<String>,
    /// Disable speculative drafting across all stages (alias for `--drafter none`).
    #[arg(long, help_heading = "Model")]
    pub no_draft: bool,

    /// Explicit cluster `.toml` / `.json` config file override.
    #[arg(short = 'c', long, help_heading = "Cluster")]
    pub config: Option<PathBuf>,
    /// Run on the local Host machine only without contacting remote islands.
    #[arg(long, help_heading = "Cluster")]
    pub local: bool,
    /// Run only on Host plus the listed islands (`<id|#slot>`, comma-separated or repeatable).
    #[arg(short = 'i', long = "only", action = clap::ArgAction::Append, value_name = "ISLANDS", help_heading = "Cluster")]
    pub only: Vec<String>,
    /// Exclude specific remote islands from this run (comma-separated or repeatable).
    #[arg(long = "exclude", action = clap::ArgAction::Append, value_name = "ISLANDS", help_heading = "Cluster")]
    pub exclude: Vec<String>,
    /// Named cluster group from `[groups.<name>]` (or `"all"` to override `active_group`).
    #[arg(short = 'g', long, help_heading = "Cluster")]
    pub group: Option<String>,
    /// Explicit manual layer range pins `<island>.<compute>=<start>..<end>` (repeatable).
    #[arg(long = "stage-layers", action = clap::ArgAction::Append, help_heading = "Cluster")]
    pub stage_layers: Vec<String>,
    /// Opt-in to the experimental automatic DP layer planner when manual layers are omitted.
    #[arg(long, hide = true, help_heading = "Cluster")]
    pub auto_plan: bool,
    /// Disable automatic coalescing of adjacent same-host GPUs into a single worker process.
    #[arg(long, hide = true, help_heading = "Cluster")]
    pub no_coalesce_devices: bool,
    /// Output head and drafter owner for multi-stage runs (`auto`, `tail`, `head`; default `auto`).
    #[arg(long = "output-owner", value_enum, help_heading = "Cluster")]
    pub output_owner: Option<OutputOwnerMode>,
    /// Fail closed if any selected remote island is offline (instead of skipping it).
    #[arg(long, help_heading = "Cluster")]
    pub strict: bool,

    /// Context window length in tokens (gateway token caps follow `--ctx` unless overridden in `[gateway]`).
    #[arg(long, default_value_t = 4096, help_heading = "Engine & Resource Box")]
    pub ctx: usize,
    /// KV cache quantization format (`f16`, `q8`, `q4`, `turbo4`).
    #[arg(long, help_heading = "Engine & Resource Box")]
    pub kv: Option<String>,
    /// Minimum VRAM headroom (MiB) reserved for OS / desktop apps on the local Host.
    #[arg(long = "vram-reserve", value_name = "MIB", help_heading = "Engine & Resource Box")]
    pub vram_reserve_mib: Option<u64>,
    /// Minimum free host RAM headroom (MiB) reserved for OS / desktop apps on the local Host.
    #[arg(long = "ram-keep", value_name = "MIB", help_heading = "Engine & Resource Box")]
    pub ram_keep_mib: Option<u64>,
    /// Host RAM budget cap for local stages (e.g. `24GiB` or `0` to forbid RAM caching).
    #[arg(long = "ram-budget", value_name = "BYTES", help_heading = "Engine & Resource Box")]
    pub ram_budget: Option<String>,
    /// CPU core budget / affinity spec for local stages (e.g. `8`, `0-17`, or `0,2,4,6`).
    #[arg(long = "cpu-cores", value_name = "SPEC", help_heading = "Engine & Resource Box")]
    pub cpu_cores: Option<String>,
    /// Explicit prefill chunk ceiling override (omitted = let the engine choose).
    #[arg(long = "max-chunk", value_name = "ROWS", help_heading = "Engine & Resource Box")]
    pub max_chunk: Option<u32>,
    /// Engine-neutral resource-box override `key=value` (legacy; hidden).
    #[arg(long = "tune", action = clap::ArgAction::Append, value_name = "KEY=VAL", hide = true, help_heading = "Engine & Resource Box")]
    pub tune: Vec<String>,
    /// Local Host engine plugin name or path override (defaults to `[local].engine`).
    #[arg(long, help_heading = "Engine & Resource Box")]
    pub engine: Option<PathBuf>,
    /// Local Host backend override (`auto`, `cuda`, `metal`, `vulkan`, `hip`, `opencl`, `hexagon`, `cpu`).
    #[arg(long, help_heading = "Engine & Resource Box")]
    pub backend: Option<String>,
    /// Raw argument passed verbatim to the local Host engine wrapper (legacy; pass after `--`).
    #[arg(long = "engine-arg", action = clap::ArgAction::Append, allow_hyphen_values = true, value_name = "ARG", hide = true, help_heading = "Engine & Resource Box")]
    pub engine_arg: Vec<String>,
    /// Enable per-window / per-stage millisecond diagnostic trace.
    #[arg(long, help_heading = "Engine & Resource Box")]
    pub trace: bool,
    /// Optional path for engine-internal stage X-ray logs.
    #[arg(long, help_heading = "Engine & Resource Box")]
    pub trace_stage_log: Option<PathBuf>,

    /// Gateway HTTP bind address (default `127.0.0.1:8080`; non-loopback requires `--api-key-from`).
    #[arg(short = 'b', long, default_value = "127.0.0.1:8080", help_heading = "Gateway")]
    pub bind: SocketAddr,
    /// Bearer API key source (`file:<path>`, `env:<VAR>`, or `stdin`; raw keys on argv are forbidden).
    #[arg(long = "api-key-from", value_name = "SOURCE", help_heading = "Gateway")]
    pub api_key_from: Option<String>,
    /// Automatically pause and release workers after idle duration (e.g. `10m`, `300s`, `0`).
    #[arg(long = "idle-unload", value_name = "DURATION", help_heading = "Gateway")]
    pub idle_unload: Option<String>,
    /// Validate config, auth, and local hardware probe without opening the HTTP listener.
    #[arg(long, help_heading = "Gateway")]
    pub dry_run: bool,

    /// Extra raw engine arguments passed verbatim after `--` (forwarded to local Host engine wrapper).
    #[arg(last = true, value_name = "ENGINE_ARGS", help_heading = "Engine & Resource Box")]
    pub raw_engine_args: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_role_parser_accepts_exact_variants_and_rejects_typos() {
        assert_eq!(parse_slice_role("head").unwrap(), CliSliceRole::Head);
        assert_eq!(parse_slice_role("STAGE").unwrap(), CliSliceRole::Stage);
        assert_eq!(parse_slice_role("tail").unwrap(), CliSliceRole::Tail);
        assert!(parse_slice_role("prefix").is_err());
        assert!(parse_slice_role("worker").is_err());
        assert!(parse_slice_role("").is_err());
    }

    #[test]
    fn new_5_plus_1_cli_parses_cleanly_and_rejects_raw_secrets_and_legacy_commands() {
        assert!(Cli::try_parse_from(["accord"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "setup", "--non-interactive"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "link"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "link", "-g", "home"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "link", "open", "-y"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "link", "open", "-g", "home", "-y"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "link", "rm", "worker_1"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "link", "rm", "#1", "--json"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "link", "remove", "--all"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "link", "out"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "link", "out", "host_main", "--json"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "group"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "group", "ls", "--json"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "group", "set", "duo", "#1", "worker_2"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "group", "use", "duo"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "group", "use", "all"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "group", "rm", "duo"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "link", "into", "192.0.2.20", "K9W2-7R4M"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "accord",
                "link",
                "into",
                "192.0.2.20",
                "K9W2-7R4M",
                "--engine",
                "/opt/accord-engine-cpu",
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "accord",
                "link",
                "-i",
                "192.0.2.20",
                "--engine",
                "/opt/accord-engine-cpu",
            ])
            .is_ok()
        );
        assert!(Cli::try_parse_from(["accord", "link", "join", "192.0.2.20"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "accord",
                "link",
                "--bind",
                "127.0.0.1:30560",
                "--stage-port",
                "30561",
                "--expert-port",
                "30562",
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "accord",
                "link",
                "into",
                "127.0.0.1:30551",
                "K9W2-7R4M",
                "--bind",
                "127.0.0.1:30560",
                "--stage-port",
                "30561",
                "--expert-port",
                "30562",
            ])
            .is_ok()
        );
        assert!(Cli::try_parse_from(["accord", "link", "--stage-port", "0"]).is_err());
        assert!(Cli::try_parse_from(["accord", "link", "--stage-port", "70000"]).is_err());
        assert!(Cli::try_parse_from(["accord", "link", "--expert-port", "0"]).is_err());
        assert!(Cli::try_parse_from(["accord", "link", "--expert-port", "70000"]).is_err());
        assert!(
            Cli::try_parse_from([
                "accord",
                "link",
                "into",
                "127.0.0.1:30551",
                "--stage-port",
                "0",
            ])
            .is_err()
        );
        assert!(Cli::try_parse_from(["accord", "up"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "up", "--local"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "up", "--no-coalesce-devices"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "up", "-i", "#1", "--exclude", "w2"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "up", "qwen38", "--tune", "max_chunk=256"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "down", "--purge-cache"]).is_err());
        let parsed_up = Cli::try_parse_from([
            "accord",
            "up",
            "qwen38",
            "--vram-reserve",
            "1728",
            "--ram-keep",
            "8192",
            "--ram-budget",
            "24GiB",
            "--cpu-cores",
            "0-17",
            "--max-chunk",
            "1024",
            "--drafter",
            "mtp",
            "--engine-arg",
            "--verbose",
            "--",
            "--adapt-every",
            "64",
            "--dflash-block",
            "8",
        ])
        .unwrap();
        let Some(Command::Up(up_args)) = parsed_up.cmd else {
            panic!("expected Command::Up");
        };
        assert_eq!(up_args.drafter.as_deref(), Some("mtp"));
        assert_eq!(up_args.vram_reserve_mib, Some(1728));
        assert_eq!(up_args.ram_keep_mib, Some(8192));
        assert_eq!(up_args.ram_budget.as_deref(), Some("24GiB"));
        assert_eq!(up_args.cpu_cores.as_deref(), Some("0-17"));
        assert_eq!(up_args.max_chunk, Some(1024));
        assert_eq!(up_args.engine_arg, vec!["--verbose"]);
        assert_eq!(
            up_args.raw_engine_args,
            vec!["--adapt-every", "64", "--dflash-block", "8"]
        );
        assert!(Cli::try_parse_from(["accord", "status", "--json"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "status", "-t"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "status", "--telemetry", "--json"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "ps", "--json"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "logs", "mini_pc"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "accord", "logs", "--all", "--role", "expert", "--tail", "50", "-f", "--out",
                "out_dir", "--json",
            ])
            .is_ok()
        );
        // Invalid `accord logs` combinations MUST fail.
        assert!(Cli::try_parse_from(["accord", "logs"]).is_err());
        assert!(Cli::try_parse_from(["accord", "logs", "mini_pc", "--all"]).is_err());
        assert!(Cli::try_parse_from(["accord", "logs", "mini_pc", "--role", "bogus"]).is_err());
        assert!(Cli::try_parse_from(["accord", "cache", "ls", "--json"]).is_ok());
        assert!(
            Cli::try_parse_from(["accord", "cache", "prune", "--older-than", "7d", "--dry-run"])
                .is_ok()
        );
        assert!(Cli::try_parse_from(["accord", "cache", "prune", "--all", "--json"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "doctor", "--json"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "model", "ls"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "accord",
                "model",
                "add",
                "qwen4",
                "m.gguf",
                "--draft",
                "d.gguf",
                "--default",
                "--force",
                "--json",
            ])
            .is_ok()
        );
        assert!(Cli::try_parse_from(["accord", "model", "rm", "qwen4", "--json"]).is_ok());
        assert!(Cli::try_parse_from(["accord", "model", "default", "qwen4"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "accord",
                "model",
                "slice",
                "-m",
                "m.gguf",
                "--first-layer",
                "0",
                "--end-layer",
                "4",
                "--role",
                "tail",
                "-o",
                "out.gguf",
                "--overwrite",
            ])
            .is_ok()
        );

        // Raw secret flags and removed legacy commands MUST fail.
        assert!(Cli::try_parse_from(["accord", "up", "--api-key", "plain"]).is_err());
        assert!(Cli::try_parse_from(["accord", "up", "--secret", "plain"]).is_err());
        assert!(Cli::try_parse_from(["accord", "agent"]).is_err());
        assert!(Cli::try_parse_from(["accord", "add", "192.0.2.30"]).is_err());
        assert!(Cli::try_parse_from(["accord", "check-config"]).is_err());
    }

    #[test]
    fn output_owner_flag_and_parser_accept_auto_tail_head_and_reject_invalid() {
        for (raw, exp) in [
            ("auto", OutputOwnerMode::Auto),
            ("tail", OutputOwnerMode::Tail),
            ("head", OutputOwnerMode::Head),
        ] {
            let parsed = Cli::try_parse_from(["accord", "up", "--output-owner", raw]).unwrap();
            let Some(Command::Up(up_args)) = parsed.cmd else {
                panic!("expected Command::Up");
            };
            assert_eq!(up_args.output_owner, Some(exp));
            assert_eq!(parse_output_owner_mode(raw).unwrap(), exp);
        }
        let default_parsed = Cli::try_parse_from(["accord", "up"]).unwrap();
        let Some(Command::Up(up_args)) = default_parsed.cmd else {
            panic!("expected Command::Up");
        };
        assert_eq!(up_args.output_owner, None);
        assert!(Cli::try_parse_from(["accord", "up", "--output-owner", "middle"]).is_err());
        assert!(parse_output_owner_mode("middle").is_err());
    }
}
