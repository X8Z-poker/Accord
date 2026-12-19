//! Secret loading without CLI `argv` exposure, in-place scrubbing, RFC 6750 bearer validation,
//! and fixed-size constant-time digest comparison.

use accord_wire::{SHA256_BYTES, ct_eq_32, sha256, zeroize_bytes};
use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeSet;
use std::fmt;
use std::io::{self, BufRead};
use std::path::Path;

/// Validate RFC 6750 §2.1 bearer token grammar: `1*(ALPHA / DIGIT / "-" / "." / "_" / "~" / "+" / "/") *"="`.
/// Rejects whitespace, control characters, quotes, and colons before hashing.
pub fn is_valid_bearer_token(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    let mut seen_eq = false;
    let mut non_eq_count = 0usize;
    for &b in bytes {
        if b == b'=' {
            seen_eq = true;
            continue;
        }
        if seen_eq {
            return false;
        }
        let ok = b.is_ascii_alphanumeric()
            || matches!(b, b'-' | b'.' | b'_' | b'~' | b'+' | b'/');
        if !ok {
            return false;
        }
        non_eq_count += 1;
    }
    non_eq_count > 0
}

/// RAII buffer that wipes its owned UTF-8 bytes on drop (even on parse error).
struct ZeroizingString(String);

impl ZeroizingString {
    fn new(s: String) -> Self {
        Self(s)
    }

    fn as_str(&self) -> &str {
        &self.0
    }

    fn into_secret(mut self) -> Result<SecretString> {
        let trimmed_end = self.0.trim_end_matches(&['\r', '\n', ' ', '\t'][..]).len();
        if trimmed_end < self.0.len() {
            // SAFETY: truncating at a UTF-8 char boundary and zeroizing trailing slack first.
            unsafe {
                let bytes = self.0.as_bytes_mut();
                zeroize_bytes(&mut bytes[trimmed_end..]);
            }
            self.0.truncate(trimmed_end);
        }
        let leading = self.0.len() - self.0.trim_start_matches(&[' ', '\t'][..]).len();
        if leading > 0 {
            let remaining = self.0.len() - leading;
            // SAFETY: shifting valid UTF-8 bytes left inside owned Vec<u8>, wiping vacated tail.
            unsafe {
                let bytes = self.0.as_bytes_mut();
                bytes.copy_within(leading.., 0);
                zeroize_bytes(&mut bytes[remaining..]);
            }
            self.0.truncate(remaining);
        }
        ensure!(!self.0.is_empty(), "secret value must not be empty");
        let moved = std::mem::take(&mut self.0);
        Ok(SecretString { inner: moved })
    }
}

impl Drop for ZeroizingString {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            // SAFETY: overwriting UTF-8 buffer with ASCII NUL preserves UTF-8 validity.
            unsafe {
                zeroize_bytes(self.0.as_bytes_mut());
            }
            self.0.clear();
        }
    }
}

/// Heap-backed secret string that redacts itself in `Debug`/`Display` and scrubs memory on drop.
#[derive(Clone, PartialEq, Eq)]
pub struct SecretString {
    inner: String,
}

impl SecretString {
    pub fn new(raw: String) -> Result<Self> {
        ZeroizingString::new(raw).into_secret()
    }

    pub fn as_bytes(&self) -> &[u8] {
        self.inner.as_bytes()
    }

    #[cfg(test)]
    pub fn as_str(&self) -> &str {
        &self.inner
    }

    #[cfg(test)]
    pub fn sha256_digest(&self) -> [u8; SHA256_BYTES] {
        sha256(self.inner.as_bytes())
    }
}

impl fmt::Debug for SecretString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[REDACTED]")
    }
}

impl fmt::Display for SecretString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[REDACTED]")
    }
}

impl Drop for SecretString {
    fn drop(&mut self) {
        // SAFETY: Overwriting the owned UTF-8 byte buffer with ASCII NUL bytes preserves validity.
        unsafe {
            zeroize_bytes(self.inner.as_bytes_mut());
        }
        self.inner.clear();
    }
}

/// Hashed API key entry (avoids retaining raw plaintext bearer tokens in memory and
/// guarantees fixed-size 32-byte constant-time comparison independent of token length).
#[derive(Clone, PartialEq, Eq)]
pub struct ApiKeyEntry {
    pub owner_id: String,
    token_digest: [u8; SHA256_BYTES],
}

impl ApiKeyEntry {
    #[cfg(test)]
    pub fn from_secret(owner_id: String, secret: SecretString) -> Self {
        assert!(
            is_valid_bearer_token(secret.as_bytes()),
            "test API key must satisfy RFC 6750 bearer token grammar"
        );
        let token_digest = secret.sha256_digest();
        drop(secret);
        Self {
            owner_id,
            token_digest,
        }
    }

    #[allow(dead_code)]
    pub fn matches_digest(&self, candidate_digest: &[u8; SHA256_BYTES]) -> bool {
        ct_eq_32(&self.token_digest, candidate_digest)
    }

    pub fn digest(&self) -> &[u8; SHA256_BYTES] {
        &self.token_digest
    }
}

impl fmt::Debug for ApiKeyEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ApiKeyEntry")
            .field("owner_id", &self.owner_id)
            .field("token_digest", &"[REDACTED]")
            .finish()
    }
}

/// Read an env var safely without ever exposing non-UTF-8 raw bytes via `VarError::NotUnicode`.
fn read_env_var_redacted(var: &str, label: &str) -> Result<Option<ZeroizingString>> {
    match std::env::var_os(var) {
        None => Ok(None),
        Some(os_val) => match os_val.into_string() {
            Ok(s) => Ok(Some(ZeroizingString::new(s))),
            Err(_non_utf8) => {
                bail!("{label} environment variable {var:?} contains non-UTF-8 bytes (value redacted)")
            }
        },
    }
}

/// Load an optional secret from exactly one safe source: file path, stdin, or environment variable.
pub fn load_optional_secret(
    file: Option<&Path>,
    from_stdin: bool,
    env_name: Option<&str>,
    default_env: &str,
    label: &str,
) -> Result<Option<SecretString>> {
    let explicit_count = usize::from(file.is_some())
        + usize::from(from_stdin)
        + usize::from(env_name.is_some());
    ensure!(
        explicit_count <= 1,
        "specify at most one {label} source (--*-file, --*-stdin, or --*-env)"
    );

    if let Some(path) = file {
        return Ok(Some(read_secret_file(path, label)?));
    }
    if from_stdin {
        return Ok(Some(read_secret_stdin(label)?));
    }
    if let Some(var) = env_name {
        let z = read_env_var_redacted(var, label)?
            .with_context(|| format!("{label} environment variable {var:?} is not set"))?;
        return Ok(Some(z.into_secret()?));
    }
    if let Some(z) = read_env_var_redacted(default_env, label)? {
        let sec = z.into_secret().with_context(|| {
            format!("{label} environment variable {default_env:?} is set but empty")
        })?;
        return Ok(Some(sec));
    }
    Ok(None)
}

/// Parsed `--api-key-from` source (`file:<path>`, `env:<VAR>`, or `stdin`).
/// Raw secret tokens on `argv` are never accepted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ApiKeySource {
    File(std::path::PathBuf),
    Env(String),
    Stdin,
}

pub fn parse_api_key_source(raw: &str) -> Result<ApiKeySource> {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("stdin") {
        return Ok(ApiKeySource::Stdin);
    }
    if let Some(path) = s.strip_prefix("file:") {
        let p = path.trim();
        ensure!(!p.is_empty(), "empty path in `--api-key-from file:...`");
        return Ok(ApiKeySource::File(std::path::PathBuf::from(p)));
    }
    if let Some(var) = s.strip_prefix("env:") {
        let v = var.trim();
        ensure!(!v.is_empty(), "empty variable name in `--api-key-from env:...`");
        return Ok(ApiKeySource::Env(v.to_string()));
    }
    bail!(
        "invalid --api-key-from value (redacted); expected `file:<path>`, `env:<VAR>`, or `stdin` \
         (raw secrets on CLI argv are forbidden)"
    )
}

/// Read a secret from disk without echoing its content in error messages and wiping raw buffers.
pub fn read_secret_file(path: &Path, label: &str) -> Result<SecretString> {
    #[cfg(unix)]
    check_unix_secret_file_permissions(path, label)?;

    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {label} file {}", path.display()))?;
    ZeroizingString::new(raw)
        .into_secret()
        .with_context(|| format!("{label} file {} is empty", path.display()))
}

#[cfg(unix)]
fn check_unix_secret_file_permissions(path: &Path, label: &str) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let meta = std::fs::metadata(path)
        .with_context(|| format!("failed to stat {label} file {}", path.display()))?;
    let mode = meta.permissions().mode() & 0o777;
    ensure!(
        (mode & 0o077) == 0,
        "{label} file {} has insecure permissions {:04o} (expected 0600)",
        path.display(),
        mode
    );
    Ok(())
}

fn read_secret_stdin(label: &str) -> Result<SecretString> {
    let mut line = String::new();
    let stdin = io::stdin();
    let mut handle = stdin.lock();
    let n = handle
        .read_line(&mut line)
        .with_context(|| format!("failed to read {label} from stdin"))?;
    let z = ZeroizingString::new(line);
    ensure!(n > 0, "stdin reached EOF while reading {label}");
    z.into_secret()
}

/// Parse one or more API key entries (`token` for single-key files, or explicit `owner_id:token`
/// per non-empty non-comment line for multi-key files). Enforces RFC 6750 §2.1 token grammar,
/// rejects conflicting owners for identical tokens, and rejects multiple unlabelled keys.
pub fn parse_api_key_entries(raw: &str) -> Result<Vec<ApiKeyEntry>> {
    let mut raw_entries: Vec<(Option<String>, [u8; SHA256_BYTES], usize)> = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        match trimmed.split_once(':') {
            Some((o, t)) => {
                let owner = o.trim();
                let tok = t.trim();
                ensure!(
                    !owner.is_empty() && !tok.is_empty(),
                    "line {line_no}: invalid owner:token API key entry (value redacted)"
                );
                ensure!(
                    !owner.contains(char::is_whitespace),
                    "line {line_no}: owner_id must not contain whitespace"
                );
                ensure!(
                    is_valid_bearer_token(tok.as_bytes()),
                    "line {line_no}: API token violates RFC 6750 bearer grammar (value redacted)"
                );
                raw_entries.push((Some(owner.to_string()), sha256(tok.as_bytes()), line_no));
            }
            None => {
                ensure!(
                    is_valid_bearer_token(trimmed.as_bytes()),
                    "line {line_no}: API token violates RFC 6750 bearer grammar (value redacted)"
                );
                raw_entries.push((None, sha256(trimmed.as_bytes()), line_no));
            }
        }
    }
    if raw_entries.is_empty() {
        bail!("no valid API key entries found");
    }

    let multi = raw_entries.len() > 1;
    let mut seen_digests: BTreeSet<[u8; SHA256_BYTES]> = BTreeSet::new();
    let mut entries = Vec::with_capacity(raw_entries.len());

    for (owner_opt, digest, line_no) in raw_entries {
        let owner_id = match owner_opt {
            Some(o) => o,
            None if !multi => "default".to_string(),
            None => bail!(
                "line {line_no}: multi-key configuration requires explicit `owner_id:token` on every entry"
            ),
        };
        if !seen_digests.insert(digest) {
            bail!("line {line_no}: duplicate API token assigned to multiple entries");
        }
        entries.push(ApiKeyEntry {
            owner_id,
            token_digest: digest,
        });
    }
    Ok(entries)
}

/// Load zero or more hashed [`ApiKeyEntry`] values for the Gateway API.
pub fn load_optional_api_keys(
    file: Option<&Path>,
    from_stdin: bool,
    env_name: Option<&str>,
) -> Result<Vec<ApiKeyEntry>> {
    let explicit_count = usize::from(file.is_some())
        + usize::from(from_stdin)
        + usize::from(env_name.is_some());
    ensure!(
        explicit_count <= 1,
        "specify at most one API key source (--api-key-file, --api-key-stdin, or --api-key-env)"
    );

    if let Some(path) = file {
        #[cfg(unix)]
        check_unix_secret_file_permissions(path, "API key")?;
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read API key file {}", path.display()))?;
        let z = ZeroizingString::new(raw);
        return parse_api_key_entries(z.as_str());
    }
    if from_stdin {
        let mut all = String::new();
        io::Read::read_to_string(&mut io::stdin(), &mut all)
            .context("failed to read API key(s) from stdin")?;
        let z = ZeroizingString::new(all);
        return parse_api_key_entries(z.as_str());
    }
    if let Some(var) = env_name {
        let z = read_env_var_redacted(var, "API key")?
            .with_context(|| format!("API key environment variable {var:?} is not set"))?;
        return parse_api_key_entries(z.as_str());
    }
    if let Some(z) = read_env_var_redacted("ACCORD_API_KEY", "API key")? {
        return parse_api_key_entries(z.as_str()).context(
            "ACCORD_API_KEY environment variable is set but malformed (fail closed)",
        );
    }
    Ok(Vec::new())
}

#[cfg(test)]
pub(crate) fn write_test_secret_file(path: &Path, bytes: impl AsRef<[u8]>) {
    std::fs::write(path, bytes).expect("write test secret file");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
            .expect("chmod 0600 test secret file");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secret_string_redacts_display_and_debug() {
        let s = SecretString::new("  super-secret-value\r\n".to_string()).unwrap();
        assert_eq!(s.as_str(), "super-secret-value");
        assert_eq!(format!("{s}"), "[REDACTED]");
        assert_eq!(format!("{s:?}"), "[REDACTED]");
    }

    #[test]
    fn api_key_digest_matching_enforces_rfc6750_and_rejects_ambiguous_multi_keys() {
        let single = parse_api_key_entries("abc-123_456.789+0/=\n").unwrap();
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].owner_id, "default");
        assert!(single[0].matches_digest(&sha256(b"abc-123_456.789+0/=")));
        assert!(!single[0].matches_digest(&sha256(b"abc-123_456.789+0/X")));

        let multi = parse_api_key_entries("# comment\nalice:key_a\nbob:key_b\n").unwrap();
        assert_eq!(multi.len(), 2);
        assert_eq!(multi[0].owner_id, "alice");
        assert_eq!(multi[1].owner_id, "bob");

        // Malformed bearer tokens (internal space, control char, bad `=`) MUST fail closed!
        assert!(parse_api_key_entries("bad token with spaces").is_err());
        assert!(parse_api_key_entries("alice:bad\x07tok").is_err());
        assert!(parse_api_key_entries("abc=def").is_err());
        assert!(parse_api_key_entries("===").is_err());

        // Multiple unlabelled keys sharing "default" must be rejected.
        assert!(parse_api_key_entries("key_one\nkey_two\n").is_err());
        // Duplicate token assigned to two different owners must be rejected.
        assert!(parse_api_key_entries("alice:same_key\nbob:same_key\n").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn unix_secret_and_api_key_files_fail_closed_on_loose_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!(
            "accord_secrets_perm_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let sec_path = dir.join("cluster.key");
        let key_path = dir.join("api.key");
        std::fs::write(&sec_path, "secret-value-0600\n").unwrap();
        std::fs::write(&key_path, "alice:tok_valid_123\n").unwrap();

        for loose in [0o644, 0o640, 0o604] {
            std::fs::set_permissions(&sec_path, std::fs::Permissions::from_mode(loose)).unwrap();
            let err = read_secret_file(&sec_path, "cluster secret")
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("insecure permissions"),
                "mode {loose:04o} must fail closed: {err}"
            );

            std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(loose)).unwrap();
            let key_err = load_optional_api_keys(Some(&key_path), false, None)
                .unwrap_err()
                .to_string();
            assert!(
                key_err.contains("insecure permissions"),
                "API key mode {loose:04o} must fail closed: {key_err}"
            );
        }

        std::fs::set_permissions(&sec_path, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(
            read_secret_file(&sec_path, "cluster secret").unwrap().as_str(),
            "secret-value-0600"
        );
        std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600)).unwrap();
        let loaded = load_optional_api_keys(Some(&key_path), false, None).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].owner_id, "alice");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
