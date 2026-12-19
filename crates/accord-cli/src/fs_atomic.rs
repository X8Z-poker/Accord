//! Atomic file persistence helpers using same-directory exclusive temp files and rename.
//!
//! Role: centralizes crash-safe write-temp, `sync_all()`, close, and `fs::rename()` replacement
//! across config, keystore, TOML, and sidecar writers in `accord-cli`.
//! Inputs: destination `Path` and raw bytes or UTF-8 text payload.
//! Outputs: atomically replaced destination file with zero leaked `.tmp.*` files on failure.
//! Invariants: temp files are always created in `dest`'s parent directory with `create_new(true)`
//! and closed before `fs::rename()` so Windows and Unix target overwrites succeed atomically;
//! `write_bytes_atomic_0600` enforces `0700` parent dir and `0600` file mode on Unix.

use anyhow::{Context, Result, bail};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Atomically write UTF-8 `content` to `dest` via an exclusive same-directory temp file,
/// `sync_all()`, handle close, and `fs::rename()`.
pub(crate) fn write_text_atomic(dest: &Path, content: &str) -> Result<()> {
    write_atomic_inner(dest, content.as_bytes(), false)
}

/// Atomically write `bytes` to `dest` with private permissions (`0700` parent directory and
/// `0600` file mode on Unix), `sync_all()`, handle close, and `fs::rename()`.
pub(crate) fn write_bytes_atomic_0600(dest: &Path, bytes: &[u8]) -> Result<()> {
    write_atomic_inner(dest, bytes, true)
}

fn ensure_parent_dir(parent: &Path, private_dir: bool) -> Result<()> {
    fs::create_dir_all(parent)
        .with_context(|| format!("failed to create directory {}", parent.display()))?;
    #[cfg(unix)]
    if private_dir {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(parent, fs::Permissions::from_mode(0o700))
            .with_context(|| format!("failed to chmod 0700 {}", parent.display()))?;
    }
    #[cfg(not(unix))]
    let _ = private_dir;
    Ok(())
}

fn write_atomic_inner(dest: &Path, bytes: &[u8], private_0600: bool) -> Result<()> {
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if dest.parent().is_some_and(|p| !p.as_os_str().is_empty()) {
        ensure_parent_dir(parent, private_0600)?;
    }

    let fname = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("accord.tmp");
    let pid = std::process::id();
    let mut tmp_path = PathBuf::new();
    let mut opened = None;

    for _ in 0..32 {
        let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let cand = parent.join(format!(".{fname}.tmp.{pid}.{seq}"));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        if private_0600 {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&cand) {
            Ok(f) => {
                tmp_path = cand;
                opened = Some(f);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e).with_context(|| format!("failed to create {}", cand.display()));
            }
        }
    }

    let Some(mut file) = opened else {
        bail!(
            "failed to allocate exclusive temporary file for {}",
            dest.display()
        );
    };

    let res = (|| -> Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, dest)
            .with_context(|| format!("failed to atomically replace {}", dest.display()))?;
        Ok(())
    })();

    if res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    fn make_temp_test_dir(tag: &str) -> PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "accord_fs_atomic_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn list_names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn write_text_atomic_creates_and_overwrites_without_leaving_temp_files() {
        let root = make_temp_test_dir("text");
        let target = root.join("nested").join("config.toml");

        write_text_atomic(&target, "version = 1\n").unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "version = 1\n");
        assert_eq!(list_names(target.parent().unwrap()), vec!["config.toml"]);

        // Overwrite existing target (exercises Windows replace-existing rename path).
        write_text_atomic(&target, "version = 2\n").unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "version = 2\n");
        assert_eq!(list_names(target.parent().unwrap()), vec!["config.toml"]);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn write_bytes_atomic_0600_overwrites_cleanly_and_enforces_unix_mode() {
        let root = make_temp_test_dir("secret");
        let target = root.join("private").join("secret.json");

        write_bytes_atomic_0600(&target, b"{\"k\":1}\n").unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"{\"k\":1}\n");

        write_bytes_atomic_0600(&target, b"{\"k\":2}\n").unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"{\"k\":2}\n");
        assert_eq!(list_names(target.parent().unwrap()), vec!["secret.json"]);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let file_mode = fs::metadata(&target).unwrap().permissions().mode() & 0o777;
            let dir_mode = fs::metadata(target.parent().unwrap())
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(file_mode, 0o600);
            assert_eq!(dir_mode, 0o700);
        }

        let _ = fs::remove_dir_all(&root);
    }
}
