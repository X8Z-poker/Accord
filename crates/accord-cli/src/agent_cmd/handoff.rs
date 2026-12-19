//! Credential handoff files, sanitized child spawning, wire-quant mapping, and stage parsers.
//!
//! Role: creates exclusive `0600` edge-secret handoff files, applies per-child environment
//! scrubbing via `ChildSpawnSpec` without mutating the parent process environment, maps config
//! `WireQuant` to `ActivationQuant`, and parses `--stage-secret-file` and `--stage` CLI arguments
//! into `StageConnectTarget` entries.
//! Inputs: `SecretString`, `ChildSpawnSpec`, `ClusterManifest`, and CLI stage specifications.
//! Outputs: `HandoffSecretFile`, spawned `SupervisedProcess`, and validated `StageConnectTarget`s.
//! Invariants: parent environment variables are never modified during spawn; `HandoffSecretFile::drop`
//! overwrites with zeros, syncs, and unlinks the temporary key file.

use crate::secrets::{SecretString, read_secret_file};
use accord_config::WireQuant;
use accord_engine::{ChildSpawnSpec, ClusterManifest, StageConnectTarget, SupervisedProcess};
use accord_wire::{ActivationQuant, hex_decode_32, hex_encode_32, hmac_sha256_parts, zeroize_bytes};
use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static HANDOFF_SEQ: AtomicU64 = AtomicU64::new(1);

/// Exclusive temporary file used to hand off a selected cluster secret to a supervised child
/// via `ACCORD_EDGE_SECRET_FILE` (zero raw secret bytes in `argv`; zeroized and unlinked on drop).
pub(crate) struct HandoffSecretFile {
    path: PathBuf,
    len: usize,
}

impl HandoffSecretFile {
    pub(crate) fn create(secret: &SecretString) -> Result<Self> {
        Self::create_with_prefix("accord_edge_secret", secret.as_bytes())
    }

    /// Create an exclusive `0600` handoff file containing one lowercase 64-char hex key per line
    /// (used for `ACCORD_REMOTE_EXPERTS_SECRET_FILE` so each remote expert worker uses its own
    /// derived 32-byte key without touching `ACCORD_EDGE_SECRET_FILE`).
    pub(crate) fn create_multiline_hex(hex_keys: &[String]) -> Result<Self> {
        ensure!(
            !hex_keys.is_empty(),
            "multiline expert secret handoff requires at least one 64-hex key"
        );
        let mut buf = Vec::with_capacity(hex_keys.len() * 65);
        for (idx, raw) in hex_keys.iter().enumerate() {
            let mut decoded = hex_decode_32(raw.trim()).with_context(|| {
                format!("expert secret key at index {idx} is not valid 64-char hex")
            })?;
            let normalized = hex_encode_32(&decoded);
            zeroize_bytes(&mut decoded);
            buf.extend_from_slice(normalized.as_bytes());
            buf.push(b'\n');
        }
        let res = Self::create_with_prefix("accord_ep_secrets", &buf);
        zeroize_bytes(&mut buf);
        res
    }

    fn create_with_prefix(prefix: &str, bytes: &[u8]) -> Result<Self> {
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        for _ in 0..32 {
            let seq = HANDOFF_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = dir.join(format!("{prefix}_{pid}_{seq}.key"));
            let mut opts = OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            match opts.open(&path) {
                Ok(f) => {
                    let guard = Self {
                        path,
                        len: bytes.len(),
                    };
                    {
                        let mut f = f;
                        f.write_all(bytes)?;
                        f.sync_all()?;
                    }
                    return Ok(guard);
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!("failed to create secret handoff file {}", path.display())
                    });
                }
            }
        }
        bail!("failed to allocate exclusive secret handoff file after 32 attempts")
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for HandoffSecretFile {
    fn drop(&mut self) {
        if let Ok(mut f) = File::options().write(true).open(&self.path) {
            let mut zeros = vec![0u8; self.len.max(64)];
            let _ = f.write_all(&zeros);
            let _ = f.sync_all();
            zeroize_bytes(&mut zeros);
        }
        let _ = std::fs::remove_file(&self.path);
    }
}

const SCRUBBED_HANDOFF_ENV_VARS: &[&str] = &[
    "ACCORD_EDGE_SECRET_FILE",
    "ACCORD_EDGE_SECRET",
    "ACCORD_CLUSTER_SECRET",
    "ACCORD_API_KEY",
    "ACCORD_REMOTE_EXPERTS",
    "ACCORD_REMOTE_EXPERTS_SECRET",
    "ACCORD_REMOTE_EXPERTS_SECRET_FILE",
    "ACCORD_REMOTE_EXPERTS_QUANT",
    "ACCORD_REMOTE_EXPERTS_TIMEOUT_S",
];

pub(crate) fn spawn_with_credential_handoff(
    spec: &ChildSpawnSpec,
    secret_file: Option<&Path>,
    custom_secret_env: Option<&str>,
) -> Result<SupervisedProcess> {
    spawn_with_credential_handoff_and_extra_env(spec, secret_file, custom_secret_env, &[])
}

fn env_key_eq(a: &str, b: &str) -> bool {
    #[cfg(windows)]
    {
        a.eq_ignore_ascii_case(b)
    }
    #[cfg(not(windows))]
    {
        a == b
    }
}

pub(crate) fn spawn_with_credential_handoff_and_extra_env(
    spec: &ChildSpawnSpec,
    secret_file: Option<&Path>,
    custom_secret_env: Option<&str>,
    extra_env: &[(&str, &OsStr)],
) -> Result<SupervisedProcess> {
    const CORE_CREDENTIAL_VARS: &[&str] = &[
        "ACCORD_EDGE_SECRET_FILE",
        "ACCORD_EDGE_SECRET",
        "ACCORD_CLUSTER_SECRET",
        "ACCORD_API_KEY",
    ];
    for &(k, _) in extra_env {
        ensure!(
            !CORE_CREDENTIAL_VARS.iter().any(|&core| env_key_eq(k, core)),
            "extra_env must not override core credential variable {k:?}"
        );
    }

    let mut child_spec = spec.clone();
    for &name in SCRUBBED_HANDOFF_ENV_VARS {
        child_spec.env_remove.push(name.to_string());
        child_spec.env_set.retain(|(k, _)| !env_key_eq(k, name));
    }
    if let Some(name) = custom_secret_env
        && !SCRUBBED_HANDOFF_ENV_VARS
            .iter()
            .any(|&n| env_key_eq(n, name))
    {
        child_spec.env_remove.push(name.to_string());
        child_spec.env_set.retain(|(k, _)| !env_key_eq(k, name));
    }
    if let Some(path) = secret_file {
        let path_str = path.to_str().with_context(|| {
            format!("secret handoff path is not valid UTF-8: {}", path.display())
        })?;
        child_spec
            .env_set
            .push(("ACCORD_EDGE_SECRET_FILE".to_string(), path_str.to_string()));
    }
    for &(k, v) in extra_env {
        let val_str = v
            .to_str()
            .with_context(|| format!("extra_env value for {k:?} is not valid UTF-8"))?;
        child_spec
            .env_set
            .push((k.to_string(), val_str.to_string()));
    }

    SupervisedProcess::spawn(&child_spec)
}

pub(crate) fn map_wire_quant(q: WireQuant) -> ActivationQuant {
    match q {
        WireQuant::Q8_0 => ActivationQuant::Q8_0,
        WireQuant::Bf16 => ActivationQuant::Bf16,
        WireQuant::F16 => ActivationQuant::F16,
        WireQuant::F32 => ActivationQuant::F32,
    }
}

pub(crate) fn parse_stage_secret_files(specs: &[String]) -> Result<BTreeMap<u16, SecretString>> {
    let mut out = BTreeMap::new();
    for spec in specs {
        let (id_str, path_str) = spec.split_once('=').with_context(|| {
            format!("invalid --stage-secret-file {spec:?}; expected <stage_id>=<path>")
        })?;
        let stage_id: u16 = id_str
            .trim()
            .parse()
            .with_context(|| format!("invalid stage_id in --stage-secret-file {spec:?}"))?;
        let sec = read_secret_file(Path::new(path_str.trim()), "stage edge secret")?;
        ensure!(
            out.insert(stage_id, sec).is_none(),
            "duplicate --stage-secret-file for stage_id {stage_id}"
        );
    }
    Ok(out)
}

fn derive_per_edge_secret(
    master_secret: &[u8],
    stage_id: u16,
    island_id: &str,
    responder_id: &str,
) -> Vec<u8> {
    hmac_sha256_parts(
        master_secret,
        &[
            b"accord-edge-v1:",
            &stage_id.to_le_bytes(),
            b":",
            island_id.as_bytes(),
            b":",
            responder_id.as_bytes(),
        ],
    )
    .to_vec()
}

pub(crate) fn parse_stage_targets(
    manifest: &ClusterManifest,
    specs: &[String],
    master_secret: Option<&[u8]>,
    per_stage_secrets: &BTreeMap<u16, SecretString>,
) -> Result<Vec<StageConnectTarget>> {
    let mut by_id: BTreeMap<u16, (String, SocketAddr)> = BTreeMap::new();
    for spec in specs {
        let (id_str, rest) = spec.split_once('=').with_context(|| {
            format!("invalid --stage {spec:?}; expected <stage_id>=<responder_id>@<host:port>")
        })?;
        let (responder_id, addr_str) = rest.split_once('@').with_context(|| {
            format!("invalid --stage {spec:?}; expected <stage_id>=<responder_id>@<host:port>")
        })?;
        let stage_id: u16 = id_str
            .trim()
            .parse()
            .with_context(|| format!("invalid stage_id in --stage {spec:?}"))?;
        let addr: SocketAddr = addr_str
            .trim()
            .parse()
            .with_context(|| format!("invalid socket address in --stage {spec:?}"))?;
        ensure!(
            by_id
                .insert(stage_id, (responder_id.trim().to_string(), addr))
                .is_none(),
            "duplicate --stage entry for stage_id {stage_id}"
        );
    }

    let mut targets = Vec::with_capacity(manifest.body.stages.len());
    for st in &manifest.body.stages {
        let (responder_id, addr) = by_id.remove(&st.stage_id).with_context(|| {
            format!(
                "missing --stage endpoint for manifest stage_id {}",
                st.stage_id
            )
        })?;
        let edge_secret = match per_stage_secrets.get(&st.stage_id) {
            Some(sec) => sec.as_bytes().to_vec(),
            None => {
                let master = master_secret.with_context(|| {
                    format!(
                        "missing --stage-secret-file for stage_id {} and no master cluster secret provided",
                        st.stage_id
                    )
                })?;
                derive_per_edge_secret(master, st.stage_id, &st.island_id, &responder_id)
            }
        };
        targets.push(StageConnectTarget::tcp(
            st.stage_id,
            st.island_id.clone(),
            responder_id,
            st.role,
            addr,
            edge_secret,
        ));
    }
    ensure!(
        by_id.is_empty(),
        "extra --stage endpoint(s) not present in manifest"
    );
    Ok(targets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    #[test]
    fn multiline_handoff_secret_file_writes_64hex_lines_and_unlinks_on_drop() {
        assert!(HandoffSecretFile::create_multiline_hex(&[]).is_err());
        assert!(HandoffSecretFile::create_multiline_hex(&["not-hex".into()]).is_err());

        let k1 = "AA".repeat(32);
        let k2 = "bb".repeat(32);
        let file = HandoffSecretFile::create_multiline_hex(&[k1, k2]).unwrap();
        let path = file.path().to_path_buf();
        assert!(path.is_file());

        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines, vec!["aa".repeat(32), "bb".repeat(32)]);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        drop(file);
        assert!(!path.exists(), "handoff secret file must be unlinked on drop");
    }

    #[test]
    fn credential_handoff_scrubs_ep_env_vars_and_protects_edge_secret_file() {
        // Refuses collision with ACCORD_EDGE_SECRET_FILE.
        let dummy = ChildSpawnSpec::new(PathBuf::from("nonexistent_bin_accord_test"), vec![]);
        let err = spawn_with_credential_handoff_and_extra_env(
            &dummy,
            None,
            None,
            &[("ACCORD_EDGE_SECRET_FILE", OsStr::new("/tmp/bad"))],
        )
        .err()
        .expect("collision with ACCORD_EDGE_SECRET_FILE must fail")
        .to_string();
        assert!(err.contains("ACCORD_EDGE_SECRET_FILE"), "err={err}");

        // Verify env scrubbing & restoration around spawn using a portable printenv/cmd probe.
        let edge_file =
            HandoffSecretFile::create(&SecretString::new("11".repeat(32)).unwrap()).unwrap();
        let ep_file =
            HandoffSecretFile::create_multiline_hex(&["22".repeat(32), "33".repeat(32)]).unwrap();
        let out_path = std::env::temp_dir().join(format!(
            "accord_handoff_env_check_{}.txt",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&out_path);

        #[cfg(not(windows))]
        let spec = ChildSpawnSpec::new(
            PathBuf::from("/bin/sh"),
            vec![
                "-c".into(),
                "printf 'EDGE=%s\\nEP=%s\\nEP_FILE=%s\\nEP_QUANT=%s\\nEP_SEC=%s\\nEP_TO=%s\\n' \"$ACCORD_EDGE_SECRET_FILE\" \"$ACCORD_REMOTE_EXPERTS\" \"$ACCORD_REMOTE_EXPERTS_SECRET_FILE\" \"$ACCORD_REMOTE_EXPERTS_QUANT\" \"$ACCORD_REMOTE_EXPERTS_SECRET\" \"$ACCORD_REMOTE_EXPERTS_TIMEOUT_S\" >&2".into(),
            ],
        )
        .with_stderr_log(&out_path);

        // Pre-populate ambient env vars to confirm scrubbing and exact restoration after spawn.
        let prev_ep_sec = std::env::var_os("ACCORD_REMOTE_EXPERTS_SECRET");
        let prev_ep_to = std::env::var_os("ACCORD_REMOTE_EXPERTS_TIMEOUT_S");
        unsafe {
            std::env::set_var("ACCORD_REMOTE_EXPERTS_SECRET", "ambient_leak");
            std::env::set_var("ACCORD_REMOTE_EXPERTS_TIMEOUT_S", "999");
        }

        #[cfg(windows)]
        let script_path = std::env::temp_dir().join(format!(
            "accord_handoff_env_probe_{}.cmd",
            std::process::id()
        ));
        #[cfg(windows)]
        let spec = {
            std::fs::write(
                &script_path,
                "@echo off\r\n\
                 echo EDGE=%ACCORD_EDGE_SECRET_FILE%>&2\r\n\
                 echo EP=%ACCORD_REMOTE_EXPERTS%>&2\r\n\
                 echo EP_FILE=%ACCORD_REMOTE_EXPERTS_SECRET_FILE%>&2\r\n\
                 echo EP_QUANT=%ACCORD_REMOTE_EXPERTS_QUANT%>&2\r\n\
                 echo EP_SEC=%ACCORD_REMOTE_EXPERTS_SECRET%>&2\r\n\
                 echo EP_TO=%ACCORD_REMOTE_EXPERTS_TIMEOUT_S%>&2\r\n",
            )
            .unwrap();
            let comspec = std::env::var("COMSPEC")
                .unwrap_or_else(|_| r"C:\Windows\System32\cmd.exe".to_string());
            ChildSpawnSpec::new(
                PathBuf::from(comspec),
                vec!["/C".into(), script_path.to_string_lossy().into_owned()],
            )
            .with_stderr_log(&out_path)
        };

        let mut child = spawn_with_credential_handoff_and_extra_env(
            &spec,
            Some(edge_file.path()),
            None,
            &[
                ("ACCORD_REMOTE_EXPERTS", OsStr::new("192.0.2.11:30552,192.0.2.12:30552")),
                ("ACCORD_REMOTE_EXPERTS_SECRET_FILE", ep_file.path().as_os_str()),
                ("ACCORD_REMOTE_EXPERTS_QUANT", OsStr::new("q8_0")),
            ],
        )
        .unwrap();
        let _ = child.wait_timeout_ms(5_000);

        // Ambient env vars must be restored in parent process immediately after spawn.
        assert_eq!(
            std::env::var_os("ACCORD_REMOTE_EXPERTS_SECRET"),
            Some(OsString::from("ambient_leak"))
        );
        assert_eq!(
            std::env::var_os("ACCORD_REMOTE_EXPERTS_TIMEOUT_S"),
            Some(OsString::from("999"))
        );
        unsafe {
            match prev_ep_sec {
                Some(v) => std::env::set_var("ACCORD_REMOTE_EXPERTS_SECRET", v),
                None => std::env::remove_var("ACCORD_REMOTE_EXPERTS_SECRET"),
            }
            match prev_ep_to {
                Some(v) => std::env::set_var("ACCORD_REMOTE_EXPERTS_TIMEOUT_S", v),
                None => std::env::remove_var("ACCORD_REMOTE_EXPERTS_TIMEOUT_S"),
            }
        }

        let captured = std::fs::read_to_string(&out_path).unwrap();
        let _ = std::fs::remove_file(&out_path);
        #[cfg(windows)]
        let _ = std::fs::remove_file(&script_path);
        assert!(
            captured.contains(&format!("EDGE={}", edge_file.path().display())),
            "captured={captured}"
        );
        assert!(
            captured.contains("EP=192.0.2.11:30552,192.0.2.12:30552"),
            "captured={captured}"
        );
        assert!(
            captured.contains(&format!("EP_FILE={}", ep_file.path().display())),
            "captured={captured}"
        );
        assert!(captured.contains("EP_QUANT=q8_0"), "captured={captured}");
        assert!(!captured.contains("ambient_leak"), "must scrub ambient EP secret: {captured}");
        assert!(!captured.contains("999"), "must scrub ambient EP timeout: {captured}");
    }
}
