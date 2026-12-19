//! Host-side paired island credential store (`host_keystore.json`) and local hostname helper.
//!
//! Input: JSON records loaded from `<ACCORD_HOME>/host_keystore.json` (canonical flat `islands`
//! or legacy Phase-1 `groups` map) and pairing mutations from `accord link`.
//! Output: validated `HostKeystore` persisted atomically via `write_secret_json_0600` plus
//! slot/address lookup helpers.
//! Invariants: `PairedIslandEntry` redacts `secret_hex` in `Debug` and zeroizes it on `Drop`;
//! legacy group maps migrate into flat `islands` without clobbering existing entries.

use super::{accord_data_dir, is_safe_ident, write_secret_json_0600};
use accord_engine::parse_hex_sha256;
use accord_wire::{SHA256_BYTES, zeroize_bytes};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;

/// Single paired worker entry stored in `HostKeystore`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairedIslandEntry {
    pub island_id: String,
    pub address: SocketAddr,
    pub secret_hex: String,
    pub cache_dir: String,
    /// Monotonic human slot number (`#1`, `#2`, ...; gaps preserved when peers leave).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_num: Option<u32>,
    /// Best-effort peer OS hostname captured during pairing for `#N Hostname (IP)` display.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hostname: Option<String>,
}

/// Best-effort local OS hostname without external crate dependencies.
pub fn local_hostname() -> String {
    for var in ["COMPUTERNAME", "HOSTNAME"] {
        if let Ok(v) = std::env::var(var)
            && !v.trim().is_empty()
        {
            return v.trim().to_string();
        }
    }
    #[cfg(unix)]
    if let Ok(raw) = fs::read_to_string("/etc/hostname")
        && !raw.trim().is_empty()
    {
        return raw.trim().to_string();
    }
    "local".to_string()
}

impl fmt::Debug for PairedIslandEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PairedIslandEntry")
            .field("island_id", &self.island_id)
            .field("address", &self.address)
            .field("secret_hex", &"[REDACTED]")
            .field("cache_dir", &self.cache_dir)
            .finish()
    }
}

impl PairedIslandEntry {
    pub fn secret_bytes(&self) -> Result<[u8; SHA256_BYTES]> {
        parse_hex_sha256(&self.secret_hex).context("invalid secret_hex in HostKeystore")
    }
}

impl Drop for PairedIslandEntry {
    fn drop(&mut self) {
        unsafe {
            zeroize_bytes(self.secret_hex.as_bytes_mut());
        }
    }
}

/// Persisted Host-side island credential store (`<accord_data_dir>/host_keystore.json`).
///
/// Canonical format stores 1:1 Host<->Island keys in flat `islands` keyed by `island_id`.
/// Legacy Phase-1 `groups` maps migrate losslessly into `islands` on load (preferring `"default"`
/// first, then other groups without clobbering existing entries).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostKeystore {
    pub host_id: String,
    #[serde(default)]
    pub islands: BTreeMap<String, PairedIslandEntry>,
    /// Legacy Phase-1 multi-group map, migrated into flat `islands` on load and omitted on save.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub groups: BTreeMap<String, BTreeMap<String, PairedIslandEntry>>,
}

impl HostKeystore {
    pub fn file_path() -> Result<PathBuf> {
        Ok(accord_data_dir()?.join("host_keystore.json"))
    }

    pub fn new(host_id: impl Into<String>) -> Self {
        Self {
            host_id: host_id.into(),
            islands: BTreeMap::new(),
            groups: BTreeMap::new(),
        }
    }

    fn validate_entries(&self) -> Result<()> {
        ensure!(is_safe_ident(&self.host_id), "invalid host_id {:?} in host_keystore.json", self.host_id);
        for (id, entry) in &self.islands {
            ensure!(id == &entry.island_id && is_safe_ident(id), "invalid island entry key {id:?} in host_keystore.json");
            let _ = entry.secret_bytes()?;
        }
        for (group, entries) in &self.groups {
            ensure!(is_safe_ident(group), "invalid group name {group:?} in host_keystore.json");
            for (id, entry) in entries {
                ensure!(id == &entry.island_id && is_safe_ident(id), "invalid island entry key {id:?} in host_keystore.json group {group:?}");
                let _ = entry.secret_bytes()?;
            }
        }
        Ok(())
    }

    /// Migrate legacy `groups` map into canonical flat `islands` (preferring `"default"` first,
    /// then remaining groups without clobbering existing entries), then clear `groups`.
    fn migrate_legacy_groups(&mut self) {
        if let Some(def) = self.groups.get("default") {
            for (id, entry) in def {
                self.islands.entry(id.clone()).or_insert_with(|| entry.clone());
            }
        }
        for (grp, entries) in &self.groups {
            if grp != "default" {
                for (id, entry) in entries {
                    self.islands.entry(id.clone()).or_insert_with(|| entry.clone());
                }
            }
        }
        self.groups.clear();
    }

    pub fn load_or_init(default_host_id: &str) -> Result<Self> {
        let fallback = if is_safe_ident(default_host_id) { default_host_id } else { "host_main" };
        let path = Self::file_path()?;
        if !path.exists() {
            return Ok(Self::new(fallback));
        }
        let mut raw = fs::read_to_string(&path).with_context(|| format!("failed to read {}", path.display()))?;
        let parsed: Result<Self> = serde_json::from_str(&raw).with_context(|| format!("malformed {}", path.display()));
        unsafe { zeroize_bytes(raw.as_bytes_mut()) };
        let mut ks = parsed?;
        ks.validate_entries()?;
        ks.migrate_legacy_groups();
        Ok(ks)
    }

    pub fn save(&self) -> Result<()> {
        let mut normalized = self.clone();
        normalized.validate_entries()?;
        normalized.migrate_legacy_groups();
        write_secret_json_0600(&Self::file_path()?, &normalized)
    }

    pub fn all_islands(&self) -> &BTreeMap<String, PairedIslandEntry> { &self.islands }
    pub fn find_by_address(&self, addr: SocketAddr) -> Option<&PairedIslandEntry> {
        self.islands.values().find(|e| e.address == addr)
    }
    pub fn resolve_island_selector(&self, selector: &str) -> Option<String> {
        let trimmed = selector.trim();
        if trimmed.is_empty() { return None; }
        if let Some(slot_str) = trimmed.strip_prefix('#') {
            let slot: u32 = slot_str.parse().ok()?;
            return self.islands.iter().find(|(_, e)| e.slot_num == Some(slot)).map(|(id, _)| id.clone());
        }
        self.islands.contains_key(trimmed).then(|| trimmed.to_string())
    }
    pub fn upsert_island(&mut self, entry: PairedIslandEntry) -> Option<PairedIslandEntry> {
        self.islands.insert(entry.island_id.clone(), entry)
    }
    pub fn remove_island(&mut self, island_id: &str) -> Option<PairedIslandEntry> {
        self.islands.remove(island_id)
    }
}
