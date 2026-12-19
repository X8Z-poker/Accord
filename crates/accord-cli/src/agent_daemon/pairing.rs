//! Disk-state sync, session authentication, and link revocation for `ManagedAgentServer`.
//!
//! Role: reloads persisted `agent_state.json` so local pairing or revocation updates take
//! effect live, authenticates incoming `AuthInit` sessions, and executes same-host `RevokeLink`
//! requests.
//! Inputs: `DeadlineStream` connections, persisted `AgentState`, and session host identifiers.
//! Outputs: authenticated `(AuthenticatedChannel<TcpStream>, AuthSessionContext)` or updated auth state.
//! Invariants: cross-host revocation is rejected; worker slots owned by revoked hosts are stopped
//! immediately so remaining hosts are never wedged.

use super::ManagedAgentServer;
use crate::agent_auth::{AuthMode, AuthSessionContext, authenticate_agent_session};
use crate::agent_preauth::DeadlineStream;
use crate::agent_rpc::reap_if_exited;
use crate::keystore::{AgentState, is_safe_ident};
use accord_wire::AuthenticatedChannel;
use anyhow::{Context, Result, bail, ensure};
use std::fs;
use std::net::TcpStream;
use std::path::{Path, PathBuf};

impl ManagedAgentServer {
    /// Reload `agent_state.json` from the captured `paired_state_path` so local `accord link out`
    /// revocations immediately take effect on a live standby daemon without requiring a restart,
    /// and stop any active worker owned by a revoked Host so remaining Hosts are never wedged.
    pub(super) fn sync_paired_state_from_disk(&self) {
        let Some(path) = self
            .paired_state_path
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        else {
            return;
        };
        let is_locked = matches!(
            *self.auth.lock().unwrap_or_else(|e| e.into_inner()),
            AuthMode::LockedSecret { .. }
        );
        if is_locked {
            return;
        }
        let reloaded = match AgentState::load_from_path(&path) {
            Ok(Some(mut disk_st)) => {
                if apply_effective_agent_cache_dirs(
                    &mut disk_st,
                    self.cli_cache_dir.as_deref(),
                    &self.default_cache_dir,
                )
                .is_err()
                {
                    return;
                }
                Some(disk_st)
            }
            Ok(None) => None,
            Err(_) => return,
        };
        let revoked_worker = {
            let mut auth_guard = self.auth.lock().unwrap_or_else(|e| e.into_inner());
            if matches!(*auth_guard, AuthMode::LockedSecret { .. }) {
                return;
            }
            let allowed_hosts: Option<std::collections::BTreeSet<String>> = match reloaded {
                Some(disk_st) => {
                    let keys = disk_st.hosts.keys().cloned().collect();
                    *auth_guard = AuthMode::PairedState(disk_st);
                    Some(keys)
                }
                None => {
                    *auth_guard = AuthMode::Unpaired;
                    None
                }
            };
            drop(auth_guard);
            let mut slot_guard = self.worker_slot.lock().unwrap_or_else(|e| e.into_inner());
            reap_if_exited(&mut slot_guard);
            let should_stop = slot_guard.as_ref().is_some_and(|s| {
                allowed_hosts
                    .as_ref()
                    .is_none_or(|allowed| !allowed.contains(&s.owner_host))
            });
            if should_stop { slot_guard.take() } else { None }
        };
        if let Some(mut stale) = revoked_worker {
            stale.stop();
        }
    }

    pub(super) fn authenticate_session(
        &self,
        deadline_sock: DeadlineStream,
    ) -> Result<(AuthenticatedChannel<TcpStream>, AuthSessionContext)> {
        self.sync_paired_state_from_disk();
        authenticate_agent_session(&self.auth, &self.replay_guard, deadline_sock)
    }

    pub(super) fn handle_revoke_link(
        &self,
        session_host_id: &str,
        requested_target: Option<&str>,
    ) -> Result<()> {
        let target_host = requested_target.unwrap_or(session_host_id);
        ensure!(
            is_safe_ident(target_host),
            "invalid host target {target_host:?} in RevokeLink"
        );
        ensure!(
            target_host == session_host_id,
            "cannot revoke host '{target_host}' from session authenticated as host '{session_host_id}'"
        );
        {
            let mut slot_guard = self.worker_slot.lock().unwrap_or_else(|e| e.into_inner());
            reap_if_exited(&mut slot_guard);
            if slot_guard
                .as_ref()
                .is_some_and(|s| s.owner_host == target_host)
                && let Some(mut prev) = slot_guard.take()
            {
                prev.stop();
            }
        }
        let mut auth_guard = self.auth.lock().unwrap_or_else(|e| e.into_inner());
        match &mut *auth_guard {
            AuthMode::PairedState(state) => {
                state.remove_host(target_host);
                state.save_or_remove()?;
                if state.is_empty() {
                    *auth_guard = AuthMode::Unpaired;
                }
                Ok(())
            }
            AuthMode::LockedSecret { .. } => {
                bail!("cannot revoke link on static locked-secret agent")
            }
            AuthMode::Unpaired => Ok(()),
        }
    }
}

pub(super) fn apply_effective_agent_cache_dirs(
    state: &mut AgentState,
    cli_cache_dir: Option<&Path>,
    default_cache: &Path,
) -> Result<()> {
    for entry in state.hosts.values_mut() {
        let eff = resolve_effective_agent_cache_dir(
            cli_cache_dir,
            Some(&entry.cache_dir),
            default_cache,
        );
        fs::create_dir_all(&eff)
            .with_context(|| format!("failed to create cache_dir {}", eff.display()))?;
        entry.cache_dir = eff.to_string_lossy().into_owned();
    }
    let effective_cache = resolve_effective_agent_cache_dir(
        cli_cache_dir,
        Some(&state.cache_dir),
        default_cache,
    );
    fs::create_dir_all(&effective_cache)
        .with_context(|| format!("failed to create cache_dir {}", effective_cache.display()))?;
    state.cache_dir = effective_cache.to_string_lossy().into_owned();
    Ok(())
}

pub(crate) fn resolve_effective_agent_cache_dir(
    cli_cache_dir: Option<&Path>,
    saved_cache_dir: Option<&str>,
    default_cache_dir: &Path,
) -> PathBuf {
    if let Some(explicit) = cli_cache_dir {
        return explicit.to_path_buf();
    }
    if let Some(saved) = saved_cache_dir.map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(saved);
    }
    default_cache_dir.to_path_buf()
}
