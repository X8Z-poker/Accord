//! Managed Island Agent standby daemon (used by `accord link` / `accord link into`).
//!
//! Role: binds the standby TCP control listener, enforces pre-auth and post-auth concurrency
//! and deadline limits, dispatches authenticated `AuthInit` sessions, and manages effective
//! per-host slice cache directories and local control-socket registration.
//! Inputs: `ManagedAgentArgs`, incoming `TcpStream` connections, and persisted `AgentState`.
//! Outputs: `ManagedAgentServer`, `run_managed_agent_with_ports`, and `resolve_effective_agent_cache_dir`.
//! Invariants: unauthenticated peers never exceed `max_preauth_conns` or `preauth_timeout`;
//! authenticated sessions never exceed `max_auth_conns`; shutdown stops any supervised worker
//! child before returning.

mod pairing;
mod session;

use crate::agent_auth::{AuthMode, send_busy_and_drain};
use crate::agent_preauth::{
    ActiveSockets, DeadlineStream, MAX_AUTH_CONNS, MAX_PREAUTH_CONNS, PREAUTH_TIMEOUT,
    PreauthPermit, try_acquire_auth_conn, try_acquire_preauth,
};
use crate::agent_rpc::{
    AgentRpcState, SupervisedWorkerSlot, active_worker_role, active_worker_snapshot,
    active_worker_status, join_host_from_worker,
};
use crate::inprocess_worker::InProcessWorkerBackend;
use crate::keystore::{
    AgentState, accord_default_cache_dir, invalid_island_id_message, is_safe_ident,
};
use crate::secrets::load_optional_secret;
use accord_wire::{AgentLogRing, ReplayGuard, WireOp};
use pairing::apply_effective_agent_cache_dirs;
#[cfg(test)]
pub(crate) use pairing::resolve_effective_agent_cache_dir;
use anyhow::{Context, Result, bail, ensure};
use std::fs;
use std::io::ErrorKind;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub struct ManagedAgentArgs {
    pub island: Option<String>,
    pub bind: SocketAddr,
    pub engine_bin: Option<PathBuf>,
    pub cache_dir: Option<PathBuf>,
    pub secret_file: Option<PathBuf>,
    pub secret_env: Option<String>,
    pub secret_stdin: bool,
    pub join: Option<String>,
    pub join_code: Option<String>,
    pub join_code_stdin: bool,
}

pub struct ManagedAgentServer {
    #[allow(dead_code)]
    listener: TcpListener,
    #[allow(dead_code)]
    local_addr: SocketAddr,
    island_override: Option<String>,
    engine_bin: Option<PathBuf>,
    secret_env_name: Option<String>,
    stage_port: Option<u16>,
    expert_port: Option<u16>,
    cli_cache_dir: Option<PathBuf>,
    default_cache_dir: PathBuf,
    preauth_timeout: Duration,
    max_preauth_conns: usize,
    active_preauth: AtomicUsize,
    max_auth_conns: usize,
    active_auth: AtomicUsize,
    active_session: Mutex<Option<u64>>,
    active_sockets: ActiveSockets,
    paired_state_path: Mutex<Option<PathBuf>>,
    auth: Mutex<AuthMode>,
    replay_guard: Mutex<ReplayGuard>,
    worker_slot: Mutex<Option<SupervisedWorkerSlot>>,
    rpc_state: AgentRpcState,
    inprocess_backend: Option<Arc<dyn InProcessWorkerBackend>>,
    shutdown: Arc<AtomicBool>,
}

impl ManagedAgentServer {
    pub fn bind(args: ManagedAgentArgs) -> Result<Self> {
        if let Some(ref bin) = args.engine_bin {
            ensure!(
                bin.is_file(),
                "configured --engine-bin {} does not exist",
                bin.display()
            );
        }
        if let Some(ref id) = args.island {
            ensure!(
                is_safe_ident(id),
                "{}",
                invalid_island_id_message("--island", id)
            );
        }

        let explicit_secret = load_optional_secret(
            args.secret_file.as_deref(),
            args.secret_stdin,
            args.secret_env.as_deref(),
            "ACCORD_CLUSTER_SECRET",
            "cluster secret",
        )?;

        let cli_cache_dir = args.cache_dir.clone();
        let default_cache = match &cli_cache_dir {
            Some(c) => {
                fs::create_dir_all(c)
                    .with_context(|| format!("failed to create cache_dir {}", c.display()))?;
                c.clone()
            }
            None => accord_default_cache_dir()?,
        };

        let listener = TcpListener::bind(args.bind)
            .with_context(|| format!("failed to bind Island Agent on {}", args.bind))?;
        let local_addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;

        if let Some(ref join_target) = args.join {
            let joined = join_host_from_worker(
                join_target,
                args.join_code.as_deref(),
                args.join_code_stdin,
                args.island.as_deref(),
                local_addr.port(),
                &default_cache,
            )?;
            let state_path = AgentState::file_path()?;
            println!(
                "Accord Island Agent '{}' paired with host '{}' — listening on {}",
                joined.island_id, joined.host_id, local_addr
            );
            return Ok(Self {
                listener,
                local_addr,
                island_override: args.island,
                engine_bin: args.engine_bin,
                secret_env_name: args.secret_env,
                stage_port: None,
                expert_port: None,
                cli_cache_dir,
                default_cache_dir: default_cache,
                preauth_timeout: PREAUTH_TIMEOUT,
                max_preauth_conns: MAX_PREAUTH_CONNS,
                active_preauth: AtomicUsize::new(0),
                max_auth_conns: MAX_AUTH_CONNS,
                active_auth: AtomicUsize::new(0),
                active_session: Mutex::new(None),
                active_sockets: ActiveSockets::new(),
                paired_state_path: Mutex::new(Some(state_path)),
                auth: Mutex::new(AuthMode::PairedState(joined)),
                replay_guard: Mutex::new(ReplayGuard::default()),
                worker_slot: Mutex::new(None),
                rpc_state: AgentRpcState::new(),
                inprocess_backend: None,
                shutdown: Arc::new(AtomicBool::new(false)),
            });
        }

        let mut initial_state_path: Option<PathBuf> = None;
        let auth_mode = if let Some(sec) = explicit_secret {
            let isl = args.island.clone().unwrap_or_else(|| "local".to_string());
            println!("Accord Island Agent '{isl}' listening on {local_addr} [LOCKED SECRET]");
            AuthMode::LockedSecret {
                island_id: isl,
                secret: sec,
                cache_dir: default_cache.clone(),
            }
        } else if let Some(mut saved) = AgentState::load()? {
            initial_state_path = Some(AgentState::file_path()?);
            apply_effective_agent_cache_dirs(&mut saved, cli_cache_dir.as_deref(), &default_cache)?;
            let hosts: Vec<&str> = saved.hosts.keys().map(String::as_str).collect();
            println!(
                "Accord Island Agent '{}' listening on {} [PAIRED hosts={:?}]",
                saved.island_id, local_addr, hosts
            );
            AuthMode::PairedState(saved)
        } else {
            initial_state_path = AgentState::file_path().ok();
            println!("Accord Island Agent listening on {local_addr} [UNPAIRED]");
            println!("  Pair via `accord link open` on Host and `accord link into <host>` on worker");
            AuthMode::Unpaired
        };

        Ok(Self {
            listener,
            local_addr,
            island_override: args.island,
            engine_bin: args.engine_bin,
            secret_env_name: args.secret_env,
            stage_port: None,
            expert_port: None,
            cli_cache_dir,
            default_cache_dir: default_cache,
            preauth_timeout: PREAUTH_TIMEOUT,
            max_preauth_conns: MAX_PREAUTH_CONNS,
            active_preauth: AtomicUsize::new(0),
            max_auth_conns: MAX_AUTH_CONNS,
            active_auth: AtomicUsize::new(0),
            active_session: Mutex::new(None),
            active_sockets: ActiveSockets::new(),
            paired_state_path: Mutex::new(initial_state_path),
            auth: Mutex::new(auth_mode),
            replay_guard: Mutex::new(ReplayGuard::default()),
            worker_slot: Mutex::new(None),
            rpc_state: AgentRpcState::new(),
            inprocess_backend: None,
            shutdown: Arc::new(AtomicBool::new(false)),
        })
    }

    pub fn with_stage_port(mut self, stage_port: Option<u16>) -> Result<Self> {
        if let Some(p) = stage_port {
            ensure!(p > 0, "--stage-port must be in 1..=65535, got 0");
            ensure!(
                p != self.local_addr.port(),
                "--stage-port ({p}) must differ from the standby agent --bind port ({})",
                self.local_addr.port()
            );
            ensure!(
                self.expert_port != Some(p),
                "--stage-port ({p}) must differ from --expert-port ({p})"
            );
        }
        self.stage_port = stage_port;
        Ok(self)
    }

    pub fn with_expert_port(mut self, expert_port: Option<u16>) -> Result<Self> {
        if let Some(p) = expert_port {
            ensure!(p > 0, "--expert-port must be in 1..=65535, got 0");
            ensure!(
                p != self.local_addr.port(),
                "--expert-port ({p}) must differ from the standby agent --bind port ({})",
                self.local_addr.port()
            );
            ensure!(
                self.stage_port != Some(p),
                "--expert-port ({p}) must differ from --stage-port ({p})"
            );
        }
        self.expert_port = expert_port;
        Ok(self)
    }

    /// Attach an in-process stage worker backend (used by embedded mobile/iOS hosts to avoid
    /// spawning external subprocesses).
    pub fn with_inprocess_backend(mut self, backend: Arc<dyn InProcessWorkerBackend>) -> Self {
        self.inprocess_backend = Some(backend);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_preauth_limits(mut self, timeout: Duration, max_conns: usize) -> Self {
        self.preauth_timeout = timeout;
        self.max_preauth_conns = max_conns.max(1);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_auth_conn_limit(mut self, max_conns: usize) -> Self {
        self.max_auth_conns = max_conns.max(1);
        self
    }

    #[allow(dead_code)]
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    #[allow(dead_code)]
    pub fn shutdown_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shutdown)
    }

    /// Signal graceful shutdown and close active sockets so `serve_until_shutdown` exits promptly.
    pub fn request_shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        self.active_sockets.shutdown_all();
    }

    /// Return `true` if shutdown has been requested on this server.
    pub fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }

    pub fn active_worker_status(&self) -> (bool, Option<String>) {
        active_worker_status(&self.worker_slot)
    }

    pub fn active_worker_role(&self) -> Option<&'static str> {
        active_worker_role(&self.worker_slot)
    }

    pub fn active_worker_snapshot(&self) -> (bool, Option<String>, Option<&'static str>) {
        active_worker_snapshot(&self.worker_slot)
    }

    pub fn stage_port_override(&self) -> Option<u16> {
        self.stage_port
    }

    pub fn expert_port_override(&self) -> Option<u16> {
        self.expert_port
    }

    /// Borrow the bounded in-memory log ring owned by this agent daemon.
    pub fn log_ring(&self) -> &AgentLogRing {
        self.rpc_state.log_ring()
    }

    /// Borrow the shared observability state (log ring + latest perf summary).
    pub fn rpc_state(&self) -> &AgentRpcState {
        &self.rpc_state
    }

    /// Return the active island identifier if paired or configured, or empty string if unpaired.
    pub fn current_island_id(&self) -> String {
        let guard = self.auth.lock().unwrap_or_else(|e| e.into_inner());
        match &*guard {
            AuthMode::PairedState(st) if !st.island_id.is_empty() => st.island_id.clone(),
            AuthMode::LockedSecret { island_id, .. } => island_id.clone(),
            _ => self.island_override.clone().unwrap_or_default(),
        }
    }

    /// Default cache directory configured for this agent instance.
    pub fn default_cache_dir(&self) -> &Path {
        &self.default_cache_dir
    }

    pub fn paired_host_names(&self) -> Vec<String> {
        let guard = self.auth.lock().unwrap_or_else(|e| e.into_inner());
        match &*guard {
            AuthMode::PairedState(st) => st.hosts.keys().cloned().collect(),
            AuthMode::LockedSecret { .. } => vec!["host_main".to_string()],
            AuthMode::Unpaired => Vec::new(),
        }
    }

    pub fn serve_until_shutdown(&self) -> Result<()> {
        let accept_res: Result<()> = std::thread::scope(|scope| {
            let mut idle_ticks: u32 = 0;
            while !self.shutdown.load(Ordering::Relaxed) && !crate::signal::is_interrupted() {
                match self.listener.accept() {
                    Ok((sock, _peer)) => {
                        idle_ticks = 0;
                        if sock.set_nonblocking(false).is_err() || sock.set_nodelay(true).is_err() {
                            continue;
                        }
                        let Some(permit) =
                            try_acquire_preauth(&self.active_preauth, self.max_preauth_conns)
                        else {
                            // Pre-auth slot limit reached; drop socket immediately so legitimate
                            // peers are never queued behind unauthenticated connection floods.
                            drop(sock);
                            continue;
                        };
                        if let Err(err) = std::thread::Builder::new()
                            .name("accord-agent-conn".into())
                            .spawn_scoped(scope, move || {
                                let _sock_guard = self.active_sockets.register(&sock);
                                if let Err(err) = self.handle_connection(sock, permit)
                                    && !self.shutdown.load(Ordering::Relaxed)
                                {
                                    eprintln!("accord agent connection error: {err:#}");
                                }
                            })
                        {
                            eprintln!("accord agent failed to spawn connection thread: {err}");
                        }
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => {
                        idle_ticks = idle_ticks.wrapping_add(1);
                        if idle_ticks % 20 == 0 {
                            self.sync_paired_state_from_disk();
                        }
                        std::thread::sleep(Duration::from_millis(15));
                    }
                    Err(e) => {
                        if self.shutdown.load(Ordering::Relaxed) {
                            break;
                        }
                        self.shutdown.store(true, Ordering::Relaxed);
                        self.active_sockets.shutdown_all();
                        return Err(e.into());
                    }
                }
            }
            self.active_sockets.shutdown_all();
            Ok(())
        });
        if let Some(mut slot) = self.worker_slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
            slot.stop();
        }
        accept_res
    }

    fn handle_connection(&self, sock: TcpStream, preauth_permit: PreauthPermit<'_>) -> Result<()> {
        let deadline = Instant::now() + self.preauth_timeout;
        let mut deadline_sock = DeadlineStream::new(sock, deadline, Arc::clone(&self.shutdown));
        let Some(first_op) = deadline_sock.peek_wire_op()? else {
            return Ok(());
        };
        match first_op {
            WireOp::PairInit => bail!(
                "legacy inbound PairInit is disabled on agent standby listener; \
                 pair via `accord link open` on Host and `accord link into <host>` on worker"
            ),
            WireOp::AuthInit => {
                let (mut ch, ctx) = self.authenticate_session(deadline_sock)?;
                // Release the pre-auth concurrency slot immediately after mutual authentication.
                drop(preauth_permit);
                let Some(_auth_permit) =
                    try_acquire_auth_conn(&self.active_auth, self.max_auth_conns)
                else {
                    send_busy_and_drain(&mut ch);
                    return Ok(());
                };
                self.run_authenticated_session(ch, ctx)
            }
            other => bail!("unexpected initial wire op {other:?}"),
        }
    }
}

pub fn run_managed_agent_with_ports(
    args: ManagedAgentArgs,
    stage_port: Option<u16>,
    expert_port: Option<u16>,
) -> Result<()> {
    let _ = crate::signal::install_signal_handlers();
    let srv = ManagedAgentServer::bind(args)?
        .with_stage_port(stage_port)?
        .with_expert_port(expert_port)?;
    let _ctl = match crate::run_state::LocalControlServer::start_for_agent(
        srv.local_addr().to_string(),
        srv.paired_host_names(),
        srv.shutdown_flag(),
    ) {
        Ok(c) => Some(c),
        Err(err) => {
            eprintln!("[agent] warning: could not register local run/agent.json: {err:#}");
            None
        }
    };
    srv.serve_until_shutdown()
}

#[cfg(test)]
mod tests;
