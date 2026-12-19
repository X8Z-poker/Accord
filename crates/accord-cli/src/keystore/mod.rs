//! Persistent `0600` credential keystore (`host_keystore.json`, `agent_state.json`),
//! 1:1 Host<->Island pairing migration, `acrd1:` enrollment token codec, and `ACCORD_HOME`
//! data directory resolution.
//!
//! Input: JSON state files under `ACCORD_HOME` (legacy flat, Phase-1 multi-group, or canonical
//! flat `HostKeystore.islands` / multi-host `AgentState.hosts`) and pairing entries from `accord link`.
//! Output: validated `AgentState` and `HostKeystore` structures written atomically with `0600`
//! permissions on Unix.
//! Invariants: all secret hex fields are zeroized on `Drop` and redacted in `Debug`; legacy
//! group-keyed keystores migrate losslessly into flat `HostKeystore.islands` and `AgentState.hosts`.

mod agent_state;
mod host_store;

#[allow(unused_imports)]
pub use agent_state::{AgentGroupEntry, AgentHostEntry, AgentState};
pub use crate::plugin_resolve::{
    discover_engine_bin, discover_named_engine_bin, resolve_engine_for_model,
    resolve_engine_with_precedence,
};
pub use host_store::{HostKeystore, PairedIslandEntry, local_hostname};

#[cfg(test)]
use accord_wire::{SHA256_BYTES, hex_encode_32};
use accord_wire::zeroize_bytes;
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

static ACCORD_HOME_OVERRIDE: RwLock<Option<PathBuf>> = RwLock::new(None);

/// Set or clear a process-wide thread-safe `ACCORD_HOME` directory override without mutating
/// process environment variables (required on iOS / multi-threaded embedded hosts).
pub fn set_accord_home_override(dir: Option<PathBuf>) {
    let mut guard = ACCORD_HOME_OVERRIDE
        .write()
        .unwrap_or_else(|e| e.into_inner());
    *guard = dir;
}

/// Return the currently configured in-process `ACCORD_HOME` override, if any.
pub fn accord_home_override() -> Option<PathBuf> {
    ACCORD_HOME_OVERRIDE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Human-readable allowed character pattern for island, host, and group IDs.
pub const ISLAND_ID_ALLOWED_PATTERN: &str = "[A-Za-z0-9_-]{1,64}";

/// Validate safe ASCII identifier (`[A-Za-z0-9_-]{1,64}`) for island, host, and group IDs.
pub fn is_safe_ident(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Format a consistent, actionable validation error for invalid island/identifier inputs.
pub fn invalid_island_id_message(label: &str, raw: &str) -> String {
    format!(
        "invalid {label} {raw:?}: allowed characters are ASCII letters, digits, '_', and '-' ({ISLAND_ID_ALLOWED_PATTERN}, no spaces)"
    )
}

/// Resolve the Accord user state root:
/// 1. In-process override registered via [`set_accord_home_override`],
/// 2. `ACCORD_HOME` environment variable (used for isolated testing and portable installs),
/// 3. `%LOCALAPPDATA%\Accord` on Windows,
/// 4. `$XDG_DATA_HOME/accord` or `$HOME/.local/share/accord` on Unix (or `$HOME/Library/Application Support/Accord` on iOS).
///
/// Ensures the directory exists (with `0700` permissions on Unix).
pub fn accord_data_dir() -> Result<PathBuf> {
    let dir = if let Some(inproc_dir) = accord_home_override() {
        ensure!(
            !inproc_dir.as_os_str().is_empty(),
            "ACCORD_HOME override is set but empty"
        );
        inproc_dir
    } else if let Some(override_dir) = std::env::var_os("ACCORD_HOME") {
        ensure!(!override_dir.is_empty(), "ACCORD_HOME is set but empty");
        PathBuf::from(override_dir)
    } else {
        platform_default_data_dir()?
    };

    create_private_dir_all(&dir)?;
    Ok(dir)
}

/// Default local GGUF slice cache directory (`<accord_data_dir>/cache`).
pub fn accord_default_cache_dir() -> Result<PathBuf> {
    let cache = accord_data_dir()?.join("cache");
    fs::create_dir_all(&cache)
        .with_context(|| format!("failed to create cache directory {}", cache.display()))?;
    Ok(cache)
}

#[cfg(windows)]
fn platform_default_data_dir() -> Result<PathBuf> {
    if let Some(local) = std::env::var_os("LOCALAPPDATA")
        && !local.is_empty()
    {
        return Ok(PathBuf::from(local).join("Accord"));
    }
    if let Some(profile) = std::env::var_os("USERPROFILE")
        && !profile.is_empty()
    {
        return Ok(PathBuf::from(profile)
            .join("AppData")
            .join("Local")
            .join("Accord"));
    }
    anyhow::bail!(
        "cannot determine Accord data directory: neither LOCALAPPDATA nor ACCORD_HOME is set"
    )
}

#[cfg(not(windows))]
fn platform_default_data_dir() -> Result<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME")
        && !xdg.is_empty()
    {
        return Ok(PathBuf::from(xdg).join("accord"));
    }
    if let Some(home) = std::env::var_os("HOME")
        && !home.is_empty()
        && home != "/"
    {
        #[cfg(target_os = "ios")]
        return Ok(PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("Accord"));
        #[cfg(not(target_os = "ios"))]
        return Ok(PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("accord"));
    }
    #[cfg(target_os = "android")]
    {
        return Ok(PathBuf::from("/data/local/tmp/accord"));
    }
    #[cfg(not(target_os = "android"))]
    anyhow::bail!(
        "cannot determine Accord data directory: neither XDG_DATA_HOME, HOME, nor ACCORD_HOME is set"
    )
}

fn create_private_dir_all(dir: &Path) -> Result<()> {
    fs::create_dir_all(dir)
        .with_context(|| format!("failed to create Accord data directory {}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
            .with_context(|| format!("failed to chmod 0700 {}", dir.display()))?;
    }
    Ok(())
}

/// Atomically serialize `value` as JSON via an exclusive temporary file (`0600` on Unix),
/// `sync_all()`, and rename into `dest`, scrubbing the serialized byte buffer before returning.
pub fn write_secret_json_0600<T: Serialize>(dest: &Path, value: &T) -> Result<()> {
    let mut payload = serde_json::to_vec_pretty(value).context("failed to serialize keystore JSON")?;
    payload.push(b'\n');
    let write_res = crate::fs_atomic::write_bytes_atomic_0600(dest, &payload);
    zeroize_bytes(&mut payload);
    write_res
}

pub(super) fn zeroize_string_inplace(s: &mut String) {
    unsafe {
        zeroize_bytes(s.as_bytes_mut());
    }
    s.clear();
}

/// Encode a 1-line enrollment token: `acrd1:<island_id>:<host_id>:<64-hex-secret>`.
#[cfg(test)]
pub fn encode_enroll_token(
    island_id: &str,
    host_id: &str,
    secret: &[u8; SHA256_BYTES],
) -> Result<String> {
    ensure!(
        is_safe_ident(island_id),
        "invalid island_id {island_id:?} (use ASCII letters, digits, '_', '-')"
    );
    ensure!(
        is_safe_ident(host_id),
        "invalid host_id {host_id:?} (use ASCII letters, digits, '_', '-')"
    );
    Ok(format!(
        "acrd1:{island_id}:{host_id}:{}",
        hex_encode_32(secret)
    ))
}

/// Decode an `acrd1:<island_id>:<host_id>:<64-hex-secret>` token without echoing raw token text in errors.
#[cfg(test)]
pub fn decode_enroll_token(raw: &str) -> Result<(String, String, [u8; SHA256_BYTES])> {
    let trimmed = raw.trim();
    let mut parts = trimmed.split(':');
    let Some(ver) = parts.next() else {
        anyhow::bail!("empty enrollment token");
    };
    ensure!(
        ver == "acrd1",
        "unsupported enrollment token prefix (expected 'acrd1:...')"
    );
    let Some(island_id) = parts.next() else {
        anyhow::bail!("malformed acrd1 enrollment token (missing island_id)");
    };
    let Some(host_id) = parts.next() else {
        anyhow::bail!("malformed acrd1 enrollment token (missing host_id)");
    };
    let Some(hex_sec) = parts.next() else {
        anyhow::bail!("malformed acrd1 enrollment token (missing secret)");
    };
    ensure!(
        parts.next().is_none(),
        "malformed acrd1 enrollment token (unexpected extra ':' fields)"
    );
    ensure!(
        is_safe_ident(island_id),
        "invalid island_id in enrollment token"
    );
    ensure!(
        is_safe_ident(host_id),
        "invalid host_id in enrollment token"
    );
    ensure!(
        hex_sec.len() == 64 && hex_sec.bytes().all(|b| b.is_ascii_hexdigit()),
        "enrollment token secret must be 64 hexadecimal characters"
    );
    let mut secret = [0u8; SHA256_BYTES];
    for i in 0..SHA256_BYTES {
        secret[i] = u8::from_str_radix(&hex_sec[i * 2..i * 2 + 2], 16)
            .map_err(|_| anyhow::anyhow!("invalid hex byte in enrollment token secret"))?;
    }
    Ok((island_id.to_string(), host_id.to_string(), secret))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::SocketAddr;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    fn make_tmp_home(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "accord_keystore_{tag}_{}_{}",
            std::process::id(),
            TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn enroll_token_roundtrip_and_redacted_errors() {
        let sec = [0x5Au8; 32];
        let tok = encode_enroll_token("worker_1", "host_main", &sec).unwrap();
        assert!(tok.starts_with("acrd1:worker_1:host_main:"));
        let (isl, host, dec) = decode_enroll_token(&format!("  {tok}\r\n")).unwrap();
        assert_eq!(isl, "worker_1");
        assert_eq!(host, "host_main");
        assert_eq!(dec, sec);

        let err = decode_enroll_token("acrd1:worker_1:host_main:NOT_HEX_SECRET_MARKER")
            .unwrap_err()
            .to_string();
        assert!(!err.contains("NOT_HEX_SECRET_MARKER"));
        assert!(encode_enroll_token("bad:id", "host_main", &sec).is_err());
    }

    #[test]
    fn agent_state_migrates_legacy_flat_and_phase1_groups_into_hosts() {
        let _guard = crate::ux_e2e_tests::ACCORD_HOME_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = make_tmp_home("agent_mh");
        let prev_home = std::env::var_os("ACCORD_HOME");
        // SAFETY: serialized by ACCORD_HOME_LOCK.
        unsafe { std::env::set_var("ACCORD_HOME", &dir) };

        let sec_home = "11".repeat(32);
        let sec_work = "22".repeat(32);

        // 1. Legacy flat agent_state.json migrates into hosts[host_id].
        let legacy_json = format!(
            r#"{{
  "island_id": "worker_1",
  "host_id": "host_home",
  "secret_hex": "{sec_home}",
  "cache_dir": "/tmp/cache_home"
}}"#
        );
        fs::write(dir.join("agent_state.json"), legacy_json).unwrap();
        let st = AgentState::load().unwrap().expect("legacy agent_state loads");
        assert_eq!(st.active_hosts().len(), 1);
        assert_eq!(st.last_host.as_deref(), Some("host_home"));
        assert_eq!(st.find_by_host("host_home").unwrap().secret_hex, sec_home);
        assert_eq!(st.island_id, "worker_1");

        // Debug redacts secrets everywhere.
        let dbg = format!("{st:?}");
        assert!(!dbg.contains(&sec_home), "Debug leaked secret: {dbg}");
        assert!(dbg.contains("[REDACTED]"));

        // 2. Phase-1 multi-group agent_state.json migrates losslessly into `hosts` keyed by `host_id`.
        let phase1_json = format!(
            r#"{{
  "island_id": "worker_1",
  "host_id": "host_home",
  "secret_hex": "{sec_home}",
  "cache_dir": "/tmp/cache_home",
  "last_group": "work",
  "groups": {{
    "default": {{
      "group": "default",
      "island_id": "worker_1",
      "host_id": "host_home",
      "secret_hex": "{sec_home}",
      "cache_dir": "/tmp/cache_home"
    }},
    "work": {{
      "group": "work",
      "island_id": "worker_w",
      "host_id": "host_work",
      "secret_hex": "{sec_work}",
      "cache_dir": "/tmp/cache_work"
    }}
  }}
}}"#
        );
        fs::write(dir.join("agent_state.json"), phase1_json).unwrap();
        let mut migrated = AgentState::load().unwrap().expect("phase-1 agent_state loads");
        assert_eq!(migrated.active_hosts().len(), 2);
        assert_eq!(migrated.last_host.as_deref(), Some("host_work"));
        assert_eq!(migrated.host_id, "host_work");
        assert_eq!(migrated.island_id, "worker_w");
        assert_eq!(migrated.find_by_host("host_home").unwrap().secret_hex, sec_home);
        assert_eq!(migrated.find_by_host("host_work").unwrap().secret_hex, sec_work);
        assert!(migrated.groups.is_empty());

        // Saving writes canonical `hosts` map without legacy `groups`.
        migrated.save().unwrap();
        let raw_saved = fs::read_to_string(dir.join("agent_state.json")).unwrap();
        assert!(raw_saved.contains("\"hosts\""));
        assert!(!raw_saved.contains("\"groups\""));

        let dbg2 = format!("{migrated:?}");
        assert!(!dbg2.contains(&sec_home));
        assert!(!dbg2.contains(&sec_work));

        // 3. Removing `"host_work"` keeps `"host_home"` intact; removing `"host_home"` deletes file.
        let removed_work = migrated.remove_host("host_work").unwrap();
        assert_eq!(removed_work.host_id, "host_work");
        assert_eq!(migrated.active_hosts().len(), 1);
        assert_eq!(migrated.last_host.as_deref(), Some("host_home"));
        assert_eq!(migrated.secret_hex, sec_home);
        assert!(migrated.save_or_remove().unwrap());

        assert!(migrated.remove_host("host_home").is_some());
        assert!(migrated.is_empty());
        assert!(!migrated.save_or_remove().unwrap());
        assert!(!dir.join("agent_state.json").exists());

        match prev_home {
            Some(v) => unsafe { std::env::set_var("ACCORD_HOME", v) },
            None => unsafe { std::env::remove_var("ACCORD_HOME") },
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn host_keystore_migrates_legacy_groups_and_supports_flat_selectors() {
        let _guard = crate::ux_e2e_tests::ACCORD_HOME_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = make_tmp_home("host_flat");
        let prev_home = std::env::var_os("ACCORD_HOME");
        // SAFETY: serialized by ACCORD_HOME_LOCK.
        unsafe { std::env::set_var("ACCORD_HOME", &dir) };

        let sec_def = "aa".repeat(32);
        let sec_work_dup = "bb".repeat(32);
        let sec_extra = "cc".repeat(32);
        let addr1: SocketAddr = "192.0.2.10:30550".parse().unwrap();
        let addr2: SocketAddr = "192.0.2.20:30550".parse().unwrap();

        // 1. Legacy Phase-1 host_keystore.json with `groups` migrates into canonical flat `islands`
        //    (preferring `"default"` first on colliding island IDs, merging unique entries from other groups).
        let legacy_ks = format!(
            r#"{{
  "host_id": "host_main",
  "groups": {{
    "default": {{
      "worker_1": {{
        "island_id": "worker_1",
        "address": "{addr1}",
        "secret_hex": "{sec_def}",
        "cache_dir": "",
        "slot_num": 1,
        "hostname": "mini-a"
      }}
    }},
    "work": {{
      "worker_1": {{
        "island_id": "worker_1",
        "address": "{addr2}",
        "secret_hex": "{sec_work_dup}",
        "cache_dir": "",
        "slot_num": 9,
        "hostname": "mini-dup"
      }},
      "worker_2": {{
        "island_id": "worker_2",
        "address": "{addr2}",
        "secret_hex": "{sec_extra}",
        "cache_dir": "",
        "slot_num": 2,
        "hostname": "mini-b"
      }}
    }}
  }}
}}"#
        );
        fs::write(dir.join("host_keystore.json"), legacy_ks).unwrap();
        let mut ks = HostKeystore::load_or_init("host_main").unwrap();
        assert_eq!(ks.all_islands().len(), 2);
        assert_eq!(ks.all_islands()["worker_1"].secret_hex, sec_def);
        assert_eq!(ks.all_islands()["worker_2"].secret_hex, sec_extra);
        assert!(ks.groups.is_empty());

        // 2. Helper lookups: find_by_address & resolve_island_selector (#slot and exact id).
        assert_eq!(
            ks.find_by_address(addr1).map(|e| e.island_id.as_str()),
            Some("worker_1")
        );
        assert_eq!(
            ks.find_by_address(addr2).map(|e| e.island_id.as_str()),
            Some("worker_2")
        );
        assert_eq!(ks.resolve_island_selector("#1").as_deref(), Some("worker_1"));
        assert_eq!(ks.resolve_island_selector("#2").as_deref(), Some("worker_2"));
        assert_eq!(ks.resolve_island_selector("worker_2").as_deref(), Some("worker_2"));
        assert_eq!(ks.resolve_island_selector("#99"), None);
        assert_eq!(ks.resolve_island_selector("missing"), None);

        // 3. Upsert & save omits legacy `groups` field on disk.
        let sec_rot = "dd".repeat(32);
        ks.upsert_island(PairedIslandEntry {
            island_id: "worker_1".into(),
            address: addr1,
            secret_hex: sec_rot.clone(),
            cache_dir: String::new(),
            slot_num: Some(1),
            hostname: Some("mini-a-relinked".into()),
        });
        ks.save().unwrap();
        let saved_raw = fs::read_to_string(dir.join("host_keystore.json")).unwrap();
        assert!(!saved_raw.contains("\"groups\""));

        let mut ks2 = HostKeystore::load_or_init("host_main").unwrap();
        assert_eq!(ks2.all_islands()["worker_1"].secret_hex, sec_rot);

        // 4. Remove works cleanly and persists.
        assert!(ks2.remove_island("worker_1").is_some());
        assert_eq!(ks2.all_islands().len(), 1);
        assert!(ks2.remove_island("worker_2").is_some());
        assert!(ks2.all_islands().is_empty());
        ks2.save().unwrap();

        let ks3 = HostKeystore::load_or_init("host_main").unwrap();
        assert!(ks3.all_islands().is_empty());

        match prev_home {
            Some(v) => unsafe { std::env::set_var("ACCORD_HOME", v) },
            None => unsafe { std::env::remove_var("ACCORD_HOME") },
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
