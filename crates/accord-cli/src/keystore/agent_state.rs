//! Worker-side persistent pairing state (`agent_state.json`) and multi-Host migration.
//!
//! Input: JSON records loaded from `<ACCORD_HOME>/agent_state.json` (canonical `hosts` map,
//! legacy flat fields, or Phase-1 `groups` map) and `upsert_host`/`remove_host` mutations.
//! Output: validated `AgentState` persisted atomically via `write_secret_json_0600`.
//! Invariants: secret hex fields are redacted in `Debug` and zeroized on `Drop`; legacy
//! schemas migrate losslessly into `hosts` keyed by `host_id`.

use super::{accord_data_dir, is_safe_ident, write_secret_json_0600, zeroize_string_inplace};
use accord_engine::parse_hex_sha256;
use accord_wire::{SHA256_BYTES, zeroize_bytes};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

/// Single paired Host credential stored inside [`AgentState`], keyed by `host_id`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentHostEntry {
    pub host_id: String,
    pub island_id: String,
    pub secret_hex: String,
    pub cache_dir: String,
}

impl fmt::Debug for AgentHostEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentHostEntry")
            .field("host_id", &self.host_id)
            .field("island_id", &self.island_id)
            .field("secret_hex", &"[REDACTED]")
            .field("cache_dir", &self.cache_dir)
            .finish()
    }
}

impl AgentHostEntry {
    pub fn validate(&self) -> Result<()> {
        ensure!(is_safe_ident(&self.host_id), "invalid host_id {:?} in agent_state.json", self.host_id);
        ensure!(is_safe_ident(&self.island_id), "invalid island_id {:?} in agent_state.json", self.island_id);
        let _ = parse_hex_sha256(&self.secret_hex).context("invalid 64-char hex secret in agent_state.json")?;
        ensure!(!self.cache_dir.trim().is_empty(), "empty cache_dir in agent_state.json");
        Ok(())
    }

    pub fn secret_bytes(&self) -> Result<[u8; SHA256_BYTES]> {
        parse_hex_sha256(&self.secret_hex).context("invalid secret_hex in AgentHostEntry")
    }
}

impl Drop for AgentHostEntry {
    fn drop(&mut self) {
        unsafe { zeroize_bytes(self.secret_hex.as_bytes_mut()) };
    }
}

/// Legacy Phase-1 group credential retained for backward-compatible deserialization & shims.
#[allow(dead_code)]
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentGroupEntry {
    pub group: String,
    pub island_id: String,
    pub host_id: String,
    pub secret_hex: String,
    pub cache_dir: String,
}

impl fmt::Debug for AgentGroupEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentGroupEntry")
            .field("group", &self.group)
            .field("island_id", &self.island_id)
            .field("host_id", &self.host_id)
            .field("secret_hex", &"[REDACTED]")
            .field("cache_dir", &self.cache_dir)
            .finish()
    }
}

impl AgentGroupEntry {
    fn to_host_entry(&self) -> AgentHostEntry {
        AgentHostEntry {
            host_id: self.host_id.clone(),
            island_id: self.island_id.clone(),
            secret_hex: self.secret_hex.clone(),
            cache_dir: self.cache_dir.clone(),
        }
    }
}

impl Drop for AgentGroupEntry {
    fn drop(&mut self) {
        unsafe { zeroize_bytes(self.secret_hex.as_bytes_mut()) };
    }
}

/// Persisted worker-side pairing state (`<accord_data_dir>/agent_state.json`).
///
/// Canonical format stores multi-Host credentials in `hosts` keyed by `host_id` plus `last_host`.
/// Backward-compatible with both legacy flat JSON and Phase-1 `groups` JSON on load.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentState {
    #[serde(default)]
    pub island_id: String,
    #[serde(default)]
    pub host_id: String,
    #[serde(default)]
    pub secret_hex: String,
    #[serde(default)]
    pub cache_dir: String,
    /// Last Host this worker linked into.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_host: Option<String>,
    /// Canonical multi-Host credentials keyed by `host_id`.
    #[serde(default)]
    pub hosts: BTreeMap<String, AgentHostEntry>,
    /// Legacy Phase-1 field migrated into `last_host` on load.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_group: Option<String>,
    /// Legacy Phase-1 `groups` map migrated into `hosts` on load.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub groups: BTreeMap<String, AgentGroupEntry>,
}

impl fmt::Debug for AgentState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentState")
            .field("island_id", &self.island_id)
            .field("host_id", &self.host_id)
            .field("secret_hex", &"[REDACTED]")
            .field("cache_dir", &self.cache_dir)
            .field("last_host", &self.last_host)
            .field("hosts", &self.hosts)
            .finish()
    }
}

impl AgentState {
    pub fn file_path() -> Result<PathBuf> {
        Ok(accord_data_dir()?.join("agent_state.json"))
    }

    /// Construct an `AgentState` containing a single Host entry (and synced flat compat fields).
    pub fn from_host_entry(entry: AgentHostEntry) -> Self {
        let mut st = Self {
            island_id: String::new(),
            host_id: String::new(),
            secret_hex: String::new(),
            cache_dir: String::new(),
            last_host: None,
            hosts: BTreeMap::new(),
            last_group: None,
            groups: BTreeMap::new(),
        };
        st.upsert_host(entry);
        st
    }

    /// Migrate Phase-1 `groups` map and legacy flat fields into `hosts` keyed by `host_id`,
    /// then sync primary flat compat fields from `last_host`.
    fn normalize(&mut self) {
        if !self.groups.is_empty() {
            if let Some(ref lg) = self.last_group
                && let Some(entry) = self.groups.get(lg)
                && is_safe_ident(&entry.host_id)
            {
                let hid = entry.host_id.clone();
                self.hosts.entry(hid.clone()).or_insert_with(|| entry.to_host_entry());
                if self.last_host.is_none() {
                    self.last_host = Some(hid);
                }
            }
            if let Some(def) = self.groups.get("default")
                && is_safe_ident(&def.host_id)
            {
                self.hosts
                    .entry(def.host_id.clone())
                    .or_insert_with(|| def.to_host_entry());
            }
            for entry in self.groups.values() {
                if is_safe_ident(&entry.host_id) {
                    self.hosts
                        .entry(entry.host_id.clone())
                        .or_insert_with(|| entry.to_host_entry());
                }
            }
            self.groups.clear();
            self.last_group = None;
        }
        if self.hosts.is_empty() && !self.host_id.is_empty() && !self.island_id.is_empty() {
            let entry = AgentHostEntry {
                host_id: self.host_id.clone(),
                island_id: self.island_id.clone(),
                secret_hex: self.secret_hex.clone(),
                cache_dir: self.cache_dir.clone(),
            };
            self.last_host = Some(self.host_id.clone());
            self.hosts.insert(self.host_id.clone(), entry);
        }
        self.sync_compat_fields();
    }

    fn sync_compat_fields(&mut self) {
        let chosen = self
            .last_host
            .as_deref()
            .and_then(|h| self.hosts.get(h))
            .or_else(|| self.hosts.values().next())
            .cloned();
        match chosen {
            Some(entry) => {
                zeroize_string_inplace(&mut self.secret_hex);
                self.island_id = entry.island_id.clone();
                self.host_id = entry.host_id.clone();
                self.secret_hex = entry.secret_hex.clone();
                self.cache_dir = entry.cache_dir.clone();
                self.last_host = Some(entry.host_id.clone());
            }
            None => {
                zeroize_string_inplace(&mut self.secret_hex);
                self.island_id.clear();
                self.host_id.clear();
                self.cache_dir.clear();
                self.last_host = None;
            }
        }
    }

    pub fn upsert_host(&mut self, entry: AgentHostEntry) {
        let hid = entry.host_id.clone();
        self.hosts.insert(hid.clone(), entry);
        self.last_host = Some(hid);
        self.sync_compat_fields();
    }

    pub fn remove_host(&mut self, host_id: &str) -> Option<AgentHostEntry> {
        let removed = self.hosts.remove(host_id);
        if self.last_host.as_deref() == Some(host_id) {
            self.last_host = self.hosts.keys().next().cloned();
        }
        self.sync_compat_fields();
        removed
    }

    pub fn active_hosts(&self) -> Vec<&AgentHostEntry> { self.hosts.values().collect() }
    #[cfg(test)]
    pub fn find_by_host(&self, host_id: &str) -> Option<&AgentHostEntry> { self.hosts.get(host_id) }
    pub fn is_empty(&self) -> bool { self.hosts.is_empty() }

    pub fn validate(&self) -> Result<()> {
        if self.hosts.is_empty() {
            ensure!(is_safe_ident(&self.island_id), "invalid island_id {:?} in agent_state.json", self.island_id);
            ensure!(is_safe_ident(&self.host_id), "invalid host_id {:?} in agent_state.json", self.host_id);
            let _ = parse_hex_sha256(&self.secret_hex).context("invalid 64-char hex secret in agent_state.json")?;
            ensure!(!self.cache_dir.trim().is_empty(), "empty cache_dir in agent_state.json");
            return Ok(());
        }
        for (key, entry) in &self.hosts {
            ensure!(key == &entry.host_id, "mismatched host key {key:?} vs entry.host_id {:?} in agent_state.json", entry.host_id);
            entry.validate()?;
        }
        if let Some(ref h) = self.last_host {
            ensure!(is_safe_ident(h), "invalid last_host {h:?} in agent_state.json");
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn secret_bytes(&self) -> Result<[u8; SHA256_BYTES]> {
        parse_hex_sha256(&self.secret_hex).context("invalid secret_hex in AgentState")
    }

    pub fn load_from_path(path: &Path) -> Result<Option<Self>> {
        if !path.exists() {
            return Ok(None);
        }
        let mut raw = fs::read_to_string(path).with_context(|| format!("failed to read {}", path.display()))?;
        let parsed: Result<Self> = serde_json::from_str(&raw).with_context(|| format!("malformed {}", path.display()));
        unsafe { zeroize_bytes(raw.as_bytes_mut()) };
        let mut state = parsed?;
        state.normalize();
        state.validate()?;
        Ok(Some(state))
    }

    pub fn load() -> Result<Option<Self>> {
        Self::load_from_path(&Self::file_path()?)
    }

    pub fn save(&self) -> Result<()> {
        let mut normalized = self.clone();
        normalized.normalize();
        normalized.validate()?;
        write_secret_json_0600(&Self::file_path()?, &normalized)
    }

    /// Save `agent_state.json` if at least one Host remains, or remove the file when empty.
    pub fn save_or_remove(&self) -> Result<bool> {
        let path = Self::file_path()?;
        if self.hosts.is_empty() && self.groups.is_empty() && self.island_id.is_empty() {
            if path.exists() {
                fs::remove_file(&path).with_context(|| format!("failed to remove {}", path.display()))?;
            }
            return Ok(false);
        }
        self.save()?;
        Ok(true)
    }
}

impl Drop for AgentState {
    fn drop(&mut self) {
        unsafe { zeroize_bytes(self.secret_hex.as_bytes_mut()) };
    }
}
