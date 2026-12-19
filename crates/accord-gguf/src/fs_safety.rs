//! OS file-identity checks, source-clobbering protection, handle-pinned `.part` staging,
//! and atomic/no-clobber publication for GGUF slicing.

use crate::fs_os::{
    file_identity_from_open_file, file_identity_os, file_identity_os_nofollow, open_dir_handle,
};
#[cfg(unix)]
use crate::fs_os::{
    UNIX_AT_REMOVEDIR, unix_linkat, unix_mkdirat_0700, unix_open_exclusive_part,
    unix_open_stage_dir_nofollow, unix_renameat, unix_unlinkat,
};
#[cfg(windows)]
use crate::fs_os::{
    open_exclusive_part_handle, win_mark_handle_delete_on_close, win_rename_open_handle_in_dir,
};
use anyhow::{Context, Result, bail, ensure};
use std::collections::HashSet;
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static PART_NONCE: AtomicU64 = AtomicU64::new(1);

/// OS-level file/directory identity resilient to symlinks, hard links, and reparse points.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FileIdentity {
    #[cfg(windows)]
    Win128 {
        volume_serial: u64,
        file_id: [u8; 16],
    },
    #[cfg(windows)]
    Win64 {
        volume_serial: u32,
        file_index: u64,
    },
    #[cfg(unix)]
    Unix {
        dev: u64,
        ino: u64,
    },
}

/// Resolves the OS file identity of an already-open file handle.
pub fn file_identity_handle(file: &File) -> Result<FileIdentity> {
    file_identity_from_open_file(file).context("failed to query OS file identity from handle")
}

/// Resolves the OS file identity of an existing file or directory (following symlinks/junctions).
pub fn file_identity(path: &Path) -> Result<FileIdentity> {
    file_identity_os(path)
        .with_context(|| format!("failed to query OS file identity for {}", path.display()))
}

/// Resolves the OS file identity if `path` exists; returns `Ok(None)` ONLY when the target
/// genuinely does not exist (`NotFound`), propagating all other OS/permission errors.
pub fn file_identity_if_exists(path: &Path) -> Result<Option<FileIdentity>> {
    match file_identity_os(path) {
        Ok(id) => Ok(Some(id)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| {
            format!(
                "failed to query OS file identity for existing/inaccessible path {}",
                path.display()
            )
        }),
    }
}

/// Returns `true` if `path` is a regular file, `false` if it does not exist (`NotFound`), and
/// returns an error if it is a non-regular file or inaccessible due to permissions/I/O.
pub fn check_regular_file(path: &Path) -> Result<bool> {
    match std::fs::metadata(path) {
        Ok(meta) => {
            ensure!(
                meta.is_file(),
                "path {} exists but is not a regular file",
                path.display()
            );
            Ok(true)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e).with_context(|| format!("failed to stat {}", path.display())),
    }
}

/// Returns `true` if two paths refer to the same existing file/directory (via OS file identity
/// or resolved canonical path) or resolve to the same target location inside an existing parent.
/// Propagates unexpected OS/permission errors rather than returning `Ok(false)`.
pub fn paths_alias(a: &Path, b: &Path) -> Result<bool> {
    let id_a = file_identity_if_exists(a)?;
    let id_b = file_identity_if_exists(b)?;
    if let (Some(ia), Some(ib)) = (id_a, id_b) {
        if ia == ib {
            return Ok(true);
        }
        let ca = canonicalize_strict(a)?;
        let cb = canonicalize_strict(b)?;
        return Ok(canonical_paths_equal(&ca, &cb));
    }

    let ra = resolve_target_path_strict(a)?;
    let rb = resolve_target_path_strict(b)?;
    if let (Some(pa), Some(pb)) = (ra, rb) {
        return Ok(canonical_paths_equal(&pa, &pb));
    }
    Ok(false)
}

/// Verifies that `out_path` does NOT alias any input shard or any shard's parent directory
/// (`model_dir`), checking both resolved canonical paths and OS file identities.
pub fn ensure_output_does_not_alias_sources(
    out_path: &Path,
    shard_paths: &[PathBuf],
) -> Result<()> {
    ensure!(
        !out_path.as_os_str().is_empty(),
        "output GGUF path must not be empty"
    );
    let out_file_name = out_path
        .file_name()
        .context("output GGUF path must name a file, not a directory or root")?;
    ensure!(!out_file_name.is_empty(), "output GGUF filename is empty");

    match std::fs::metadata(out_path) {
        Ok(meta) => ensure!(
            !meta.is_dir(),
            "output path {} refers to a directory",
            out_path.display()
        ),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(e).with_context(|| {
                format!(
                    "failed to inspect output path {} for alias protection",
                    out_path.display()
                )
            });
        }
    }

    let mut protected_ids: HashSet<FileIdentity> = HashSet::new();
    let mut protected_canon: Vec<PathBuf> = Vec::new();
    let mut protected_dirs: Vec<PathBuf> = Vec::new();

    for sp in shard_paths {
        let id = file_identity(sp)?;
        protected_ids.insert(id);
        protected_canon.push(canonicalize_strict(sp)?);

        let parent = parent_dir_for(sp);
        protected_ids.insert(file_identity(parent)?);
        protected_dirs.push(canonicalize_strict(parent)?);
    }

    if let Some(out_id) = file_identity_if_exists(out_path)? {
        ensure!(
            !protected_ids.contains(&out_id),
            "refusing to write output {}: aliases an input shard or source model directory (OS file identity match)",
            out_path.display()
        );
        let out_canon = canonicalize_strict(out_path)?;
        for p in protected_canon.iter().chain(protected_dirs.iter()) {
            ensure!(
                !canonical_paths_equal(&out_canon, p),
                "refusing to write output {}: canonical path aliases protected source {}",
                out_path.display(),
                p.display()
            );
        }
    }

    if let Some(resolved_out) = resolve_target_path_strict(out_path)? {
        for p in protected_canon.iter().chain(protected_dirs.iter()) {
            ensure!(
                !canonical_paths_equal(&resolved_out, p),
                "refusing to write output {}: resolved path aliases protected source {}",
                out_path.display(),
                p.display()
            );
        }
    }

    Ok(())
}

/// Pinned staged `.part` file + open parent directory handle (plus private `0o700` staging
/// directory handle on Unix). Zero pathname fallbacks on publication or cleanup.
pub struct StagedPartFile {
    file: Option<File>,
    parent_handle: File,
    #[cfg(unix)]
    stage_dir_handle: File,
    #[cfg(unix)]
    stage_dir_leaf: String,
    path: PathBuf,
    parent_dir: PathBuf,
    part_identity: FileIdentity,
    parent_identity: FileIdentity,
    cleanup_armed: bool,
}

impl StagedPartFile {
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn part_identity(&self) -> FileIdentity {
        self.part_identity
    }

    pub fn file_mut(&mut self) -> Result<&mut File> {
        self.file
            .as_mut()
            .context("internal error: staged part handle already taken")
    }

    pub fn verify_pinned_identities(&mut self) -> Result<()> {
        let cur_parent = file_identity(&self.parent_dir)?;
        ensure!(
            cur_parent == self.parent_identity,
            "destination directory {} changed identity during staging (concurrent modification)",
            self.parent_dir.display()
        );
        if let Some(f) = self.file.as_ref() {
            ensure!(
                file_identity_handle(f)? == self.part_identity,
                "staged part handle identity diverged before publication"
            );
        }
        // Use no-follow symlink_metadata so a substituted symlink pointing to the verified inode
        // is rejected cleanly rather than passing identity verification!
        let path_id = file_identity_os_nofollow(&self.path).with_context(|| {
            format!(
                "failed to verify staged part file identity without following symlinks: {}",
                self.path.display()
            )
        })?;
        if path_id != Some(self.part_identity) {
            #[cfg(windows)]
            if let Some(f) = self.file.as_ref() {
                let _ = win_mark_handle_delete_on_close(f);
            }
            self.cleanup_armed = false;
            bail!(
                "staged part file {} changed identity before publication (concurrent replacement)",
                self.path.display()
            );
        }
        Ok(())
    }
}

impl Drop for StagedPartFile {
    fn drop(&mut self) {
        if !self.cleanup_armed {
            return;
        }
        #[cfg(windows)]
        if let Some(f) = self.file.as_ref() {
            let _ = win_mark_handle_delete_on_close(f);
        }
        #[cfg(unix)]
        {
            let _ = unix_unlinkat(&self.stage_dir_handle, UNIX_STAGE_LEAF, 0);
            let _ = unix_unlinkat(&self.parent_handle, &self.stage_dir_leaf, UNIX_AT_REMOVEDIR);
        }
    }
}

#[cfg(unix)]
const UNIX_STAGE_LEAF: &str = "staged.part";

/// Creates an exclusive read/write staged `.part` file and pins file + directory handles.
pub fn create_exclusive_part_file(out_path: &Path) -> Result<StagedPartFile> {
    let parent = parent_dir_for(out_path);
    std::fs::create_dir_all(parent)
        .with_context(|| format!("failed to create output directory {}", parent.display()))?;
    let parent_handle = open_dir_handle(parent)
        .with_context(|| format!("failed to open parent directory handle {}", parent.display()))?;
    let parent_identity = file_identity_handle(&parent_handle)?;

    let base_name = out_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("stage.gguf");
    let pid = std::process::id();
    let time_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);

    for attempt in 0..64u64 {
        let seq = PART_NONCE.fetch_add(1, Ordering::Relaxed);
        let nonce = time_nanos ^ seq.rotate_left(17) ^ attempt.wrapping_mul(0x9e37_79b9_7f4a_7c15);

        #[cfg(windows)]
        {
            let leaf_name = format!(".{base_name}.part.{pid}.{nonce:016x}");
            let candidate = parent.join(&leaf_name);
            match open_exclusive_part_handle(&candidate) {
                Ok(file) => {
                    let part_identity = match file_identity_handle(&file) {
                        Ok(id) => id,
                        Err(e) => {
                            let _ = win_mark_handle_delete_on_close(&file);
                            return Err(e);
                        }
                    };
                    return Ok(StagedPartFile {
                        file: Some(file),
                        parent_handle,
                        path: candidate,
                        parent_dir: parent.to_path_buf(),
                        part_identity,
                        parent_identity,
                        cleanup_armed: true,
                    });
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!("failed to create temporary part file {}", candidate.display())
                    });
                }
            }
        }

        #[cfg(unix)]
        {
            let stage_dir_leaf = format!(".{base_name}.part.{pid}.{nonce:016x}");
            match unix_mkdirat_0700(&parent_handle, &stage_dir_leaf) {
                Ok(()) => {
                    let stage_dir_path = parent.join(&stage_dir_leaf);
                    let stage_dir_handle = match unix_open_stage_dir_nofollow(&parent_handle, &stage_dir_leaf) {
                        Ok(h) => h,
                        Err(e) => {
                            let _ =
                                unix_unlinkat(&parent_handle, &stage_dir_leaf, UNIX_AT_REMOVEDIR);
                            return Err(e).with_context(|| {
                                format!("failed opening staging dir {}", stage_dir_path.display())
                            });
                        }
                    };
                    let part_path = stage_dir_path.join(UNIX_STAGE_LEAF);
                    let file = match unix_open_exclusive_part(&stage_dir_handle, UNIX_STAGE_LEAF) {
                        Ok(f) => f,
                        Err(e) => {
                            let _ =
                                unix_unlinkat(&parent_handle, &stage_dir_leaf, UNIX_AT_REMOVEDIR);
                            return Err(e).with_context(|| {
                                format!("failed creating staged part {}", part_path.display())
                            });
                        }
                    };
                    let part_identity = match file_identity_handle(&file) {
                        Ok(id) => id,
                        Err(e) => {
                            let _ = unix_unlinkat(&stage_dir_handle, UNIX_STAGE_LEAF, 0);
                            let _ =
                                unix_unlinkat(&parent_handle, &stage_dir_leaf, UNIX_AT_REMOVEDIR);
                            return Err(e);
                        }
                    };
                    return Ok(StagedPartFile {
                        file: Some(file),
                        parent_handle,
                        stage_dir_handle,
                        stage_dir_leaf,
                        path: part_path,
                        parent_dir: parent.to_path_buf(),
                        part_identity,
                        parent_identity,
                        cleanup_armed: true,
                    });
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!("failed creating staging directory {stage_dir_leaf}")
                    });
                }
            }
        }
    }
    bail!(
        "exhausted unique `.part` staging attempts in {}",
        parent.display()
    )
}

#[cfg(test)]
pub(crate) struct PublishTestHooks<'a> {
    pub before_publish: Option<&'a dyn Fn(&Path, &Path)>,
    #[cfg(windows)]
    pub inject_handle_rename_error: Option<&'a dyn Fn() -> io::Error>,
    #[cfg(windows)]
    pub inject_disposition_error: Option<&'a dyn Fn() -> io::Error>,
    #[cfg(unix)]
    pub inject_unlink_error: Option<&'a dyn Fn() -> io::Error>,
    #[cfg(unix)]
    pub inject_parent_fsync_error: Option<&'a dyn Fn() -> io::Error>,
}

#[cfg(test)]
impl Default for PublishTestHooks<'_> {
    fn default() -> Self {
        Self {
            before_publish: None,
            #[cfg(windows)]
            inject_handle_rename_error: None,
            #[cfg(windows)]
            inject_disposition_error: None,
            #[cfg(unix)]
            inject_unlink_error: None,
            #[cfg(unix)]
            inject_parent_fsync_error: None,
        }
    }
}

/// Publishes a synced & verified [`StagedPartFile`] using handle-pinned OS calls ONLY.
pub(crate) fn publish_staged_part(
    staged: &mut StagedPartFile,
    out_path: &Path,
    overwrite: bool,
    #[cfg(test)] hooks: &PublishTestHooks<'_>,
) -> Result<()> {
    #[cfg(test)]
    if let Some(cb) = hooks.before_publish {
        cb(staged.path(), out_path);
    }

    staged.verify_pinned_identities()?;
    let out_leaf = out_path
        .file_name()
        .and_then(|s| s.to_str())
        .context("output filename must be valid UTF-8")?;

    #[cfg(windows)]
    {
        let handle_ref = staged
            .file
            .as_ref()
            .context("staged part handle missing before Windows publish")?;
        let rename_res = {
            #[cfg(test)]
            if let Some(mk_err) = hooks.inject_handle_rename_error {
                Err(mk_err())
            } else {
                win_rename_open_handle_in_dir(handle_ref, &staged.parent_handle, out_leaf, overwrite)
            }
            #[cfg(not(test))]
            {
                win_rename_open_handle_in_dir(handle_ref, &staged.parent_handle, out_leaf, overwrite)
            }
        };
        match rename_res {
            Ok(()) => {
                staged.cleanup_armed = false;
                let _ = staged.file.take();
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                #[cfg(test)]
                if let Some(mk_disp_err) = hooks.inject_disposition_error {
                    let disp_err = mk_disp_err();
                    staged.cleanup_armed = false;
                    return Err(disp_err).with_context(|| {
                        format!(
                            "refusing to overwrite existing output {} and handle disposition cleanup failed",
                            out_path.display()
                        )
                    });
                }
                bail!(
                    "refusing to overwrite existing output {} (pass overwrite=true to replace)",
                    out_path.display()
                );
            }
            Err(e) => {
                #[cfg(test)]
                if let Some(mk_disp_err) = hooks.inject_disposition_error {
                    let disp_err = mk_disp_err();
                    staged.cleanup_armed = false;
                    return Err(disp_err).with_context(|| {
                        format!(
                            "handle publish failed for {} ({e}) and handle disposition cleanup failed",
                            out_path.display()
                        )
                    });
                }
                return Err(e).with_context(|| {
                    format!(
                        "failed to publish {} from pinned handle {}",
                        out_path.display(),
                        staged.path.display()
                    )
                });
            }
        }
    }

    #[cfg(unix)]
    {
        if overwrite {
            unix_renameat(
                &staged.stage_dir_handle,
                UNIX_STAGE_LEAF,
                &staged.parent_handle,
                out_leaf,
            )
            .with_context(|| {
                format!("failed to atomically replace {} from staging dir", out_path.display())
            })?;
            let _ = staged.file.take();
            let rm_res = {
                #[cfg(test)]
                if let Some(mk_err) = hooks.inject_unlink_error {
                    Err(mk_err())
                } else {
                    unix_unlinkat(&staged.parent_handle, &staged.stage_dir_leaf, UNIX_AT_REMOVEDIR)
                }
                #[cfg(not(test))]
                {
                    unix_unlinkat(&staged.parent_handle, &staged.stage_dir_leaf, UNIX_AT_REMOVEDIR)
                }
            };
            if let Err(err) = rm_res {
                return Err(err).with_context(|| {
                    format!(
                        "published output {} (post-publish cleanup failed removing staging dir)",
                        out_path.display()
                    )
                });
            }
            staged.cleanup_armed = false;
        } else {
            match unix_linkat(
                &staged.stage_dir_handle,
                UNIX_STAGE_LEAF,
                &staged.parent_handle,
                out_leaf,
            ) {
                Ok(()) => {
                    let _ = staged.file.take();
                    let unlink_res = {
                        #[cfg(test)]
                        if let Some(mk_err) = hooks.inject_unlink_error {
                            Err(mk_err())
                        } else {
                            unix_unlinkat(&staged.stage_dir_handle, UNIX_STAGE_LEAF, 0).and_then(
                                |()| {
                                    unix_unlinkat(
                                        &staged.parent_handle,
                                        &staged.stage_dir_leaf,
                                        UNIX_AT_REMOVEDIR,
                                    )
                                },
                            )
                        }
                        #[cfg(not(test))]
                        {
                            unix_unlinkat(&staged.stage_dir_handle, UNIX_STAGE_LEAF, 0).and_then(
                                |()| {
                                    unix_unlinkat(
                                        &staged.parent_handle,
                                        &staged.stage_dir_leaf,
                                        UNIX_AT_REMOVEDIR,
                                    )
                                },
                            )
                        }
                    };
                    if let Err(err) = unlink_res {
                        return Err(err).with_context(|| {
                            format!(
                                "published output {} (post-publish cleanup failed removing temp part)",
                                out_path.display()
                            )
                        });
                    }
                    staged.cleanup_armed = false;
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    bail!(
                        "refusing to overwrite existing output {} (pass overwrite=true to replace)",
                        out_path.display()
                    );
                }
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!(
                            "failed to publish {} from staging dir without clobbering",
                            out_path.display()
                        )
                    });
                }
            }
        }

        let sync_res = {
            #[cfg(test)]
            if let Some(mk_err) = hooks.inject_parent_fsync_error {
                Err(mk_err())
            } else {
                staged.parent_handle.sync_all()
            }
            #[cfg(not(test))]
            {
                staged.parent_handle.sync_all()
            }
        };
        if let Err(err) = sync_res {
            return Err(err).with_context(|| {
                format!(
                    "published output {} (post-publish durability failed syncing parent directory)",
                    out_path.display()
                )
            });
        }
    }

    Ok(())
}

pub fn parent_dir_for(path: &Path) -> &Path {
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

fn canonicalize_strict(path: &Path) -> Result<PathBuf> {
    std::fs::canonicalize(path)
        .with_context(|| format!("failed to canonicalize path {}", path.display()))
}

fn resolve_target_path_strict(path: &Path) -> Result<Option<PathBuf>> {
    let parent = parent_dir_for(path);
    let canon_parent = match std::fs::canonicalize(parent) {
        Ok(p) => p,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(e).with_context(|| {
                format!(
                    "failed to canonicalize parent directory {} of {}",
                    parent.display(),
                    path.display()
                )
            });
        }
    };
    let Some(fname) = path.file_name() else {
        return Ok(Some(canon_parent));
    };
    Ok(Some(canon_parent.join(fname)))
}

fn canonical_paths_equal(a: &Path, b: &Path) -> bool {
    #[cfg(windows)]
    {
        a.to_string_lossy().to_ascii_lowercase() == b.to_string_lossy().to_ascii_lowercase()
    }
    #[cfg(not(windows))]
    {
        a == b
    }
}
