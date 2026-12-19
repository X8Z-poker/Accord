//! `accord plugin <ls|add|rm>` — manage external `accord-engine-*` inference engine plugins
//! in the trusted user plugin directory (`<ACCORD_HOME>/plugins/`).
//!
//! Inputs: CLI subcommand arguments (`ls`, `add <path>`, `rm <name>`).
//! Outputs: Human-readable summaries or JSON (`--json` on `ls`) and atomic plugin installation.
//! Invariants:
//! - Enforces safe `accord-engine-*` naming via `accord_config::is_valid_engine_name`.
//! - Rejects path separators, `..` traversal, and non-regular source files.
//! - `rm` only ever removes files strictly inside `<ACCORD_HOME>/plugins/`.

use crate::keystore::accord_data_dir;
use crate::plugin_caps::{
    DiscoveredPlugin, discover_plugins_in_dirs, probe_plugin_capabilities,
};
use crate::term_style::{Style, wrap_csv_lines};
use accord_config::is_valid_engine_name;
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::fmt::Write as FmtWrite;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static PLUGIN_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug)]
pub struct PluginAddArgs {
    pub path: PathBuf,
    pub name: Option<String>,
    pub force: bool,
}

#[derive(Clone, Debug)]
pub struct PluginRmArgs {
    pub name: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct PluginListReport {
    pub plugins_dir: String,
    pub trusted_dirs: Vec<String>,
    pub plugins: Vec<DiscoveredPlugin>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PluginAddOutcome {
    pub name: String,
    pub dest_path: PathBuf,
    pub discovered: DiscoveredPlugin,
}

/// Return `<ACCORD_HOME>/plugins` (creating `<ACCORD_HOME>` if needed).
pub fn user_plugins_dir() -> Result<PathBuf> {
    Ok(accord_data_dir()?.join("plugins"))
}

/// Return all trusted plugin directories searched by Accord (`exe_dir` and `<ACCORD_HOME>/plugins`).
pub fn trusted_plugin_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        dirs.push(dir.to_path_buf());
    }
    if let Ok(user_dir) = user_plugins_dir()
        && !dirs.iter().any(|d| d == &user_dir)
    {
        dirs.push(user_dir);
    }
    dirs
}

/// Actionable setup hint shown by `plugin ls`, `doctor`, and `setup` when no engine plugin exists.
pub fn missing_plugin_hint() -> String {
    let dir_display = user_plugins_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "<ACCORD_HOME>/plugins".to_string());
    format!(
        "Hint: run 'accord plugin add <path-to-accord-engine-*>' or place accord-engine-* binaries in {dir_display}"
    )
}

/// Validate and normalize a plugin stem to `accord-engine-<suffix>` (without `.exe`),
/// rejecting path separators, `..` traversal, control characters, and invalid characters.
pub fn normalize_plugin_stem(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    ensure!(
        !trimmed.is_empty(),
        "plugin name must not be empty (expected `accord-engine-<name>`)"
    );
    ensure!(
        !trimmed.contains('/')
            && !trimmed.contains('\\')
            && !trimmed.contains(':')
            && !trimmed.contains("..")
            && !trimmed.starts_with('.'),
        "invalid plugin name {raw:?}: path separators and traversal segments are forbidden"
    );
    ensure!(
        trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')),
        "invalid plugin name {raw:?}: only ASCII letters, digits, '_', '-', and '.' are allowed"
    );

    let without_exe = if trimmed.len() >= 4
        && trimmed[trimmed.len() - 4..].eq_ignore_ascii_case(".exe")
    {
        &trimmed[..trimmed.len() - 4]
    } else {
        trimmed
    };
    ensure!(
        !without_exe.is_empty() && !without_exe.starts_with('.'),
        "invalid plugin name {raw:?}: empty stem"
    );
    let lower_stem = without_exe.to_ascii_lowercase();
    ensure!(
        !crate::plugin_resolve::has_forbidden_non_windows_plugin_ext(&lower_stem),
        "invalid plugin name {raw:?}: shared library or debug artifact extension is not allowed"
    );

    let normalized = if without_exe.len() >= "accord-engine-".len()
        && without_exe[.."accord-engine-".len()].eq_ignore_ascii_case("accord-engine-")
    {
        format!("accord-engine-{}", &without_exe["accord-engine-".len()..])
    } else {
        format!("accord-engine-{without_exe}")
    };

    let platform_name = plugin_filename_for_stem(&normalized);
    ensure!(
        is_valid_engine_name(&normalized) && is_valid_engine_name(&platform_name),
        "invalid engine plugin name {raw:?} (normalized {normalized:?}): must match `accord-engine-<name>` (<= 64 safe ASCII chars)"
    );
    Ok(normalized)
}

/// Convert a validated `accord-engine-<suffix>` stem into the platform executable filename.
pub fn plugin_filename_for_stem(stem: &str) -> String {
    #[cfg(windows)]
    {
        format!("{stem}.exe")
    }
    #[cfg(not(windows))]
    {
        stem.to_string()
    }
}

/// Collect the structured plugin list report without printing.
pub fn collect_plugin_list_report() -> Result<PluginListReport> {
    let plugins_dir = user_plugins_dir()?;
    let dirs = trusted_plugin_dirs();
    let plugins = discover_plugins_in_dirs(&dirs);
    Ok(PluginListReport {
        plugins_dir: plugins_dir.display().to_string(),
        trusted_dirs: dirs.iter().map(|d| d.display().to_string()).collect(),
        plugins,
    })
}

/// Format `accord plugin ls` human output cleanly within 80–100 columns.
pub(crate) fn format_plugin_ls_human(report: &PluginListReport, style: Style) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "{}", style.bold("Accord Engine Plugins"));
    let _ = writeln!(out, "  Trusted directories:");
    for dir in &report.trusted_dirs {
        let _ = writeln!(out, "    - {}", style.dim(dir));
    }
    if report.plugins.is_empty() {
        let _ = writeln!(out, "  Installed plugins: (none)");
        let _ = writeln!(out, "  {}", style.dim(&missing_plugin_hint()));
        return out;
    }
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "  {} ({}):",
        style.bold("Installed plugins"),
        report.plugins.len()
    );
    for p in &report.plugins {
        if let Some(ref c) = p.capabilities {
            let vs = if c.virtual_slice {
                format!("  {}", style.green("virtual_slice=yes"))
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "    - {}  {}{vs}",
                style.bold(&p.name),
                style.cyan(&format!("[{}]", c.protocol)),
            );
            let _ = writeln!(out, "      backends : {}", c.backends.join(", "));
            for line in wrap_csv_lines(&c.architectures, "      archs    : ", "                 ", 96) {
                let _ = writeln!(out, "{line}");
            }
            let _ = writeln!(out, "      path     : {}", style.dim(&p.path.display().to_string()));
        } else {
            let note = p.note.as_deref().unwrap_or("legacy");
            let _ = writeln!(out, "    - {}  ({})", style.bold(&p.name), style.yellow(note));
            let _ = writeln!(out, "      path     : {}", style.dim(&p.path.display().to_string()));
        }
    }
    out
}

/// Execute `accord plugin ls [--json]`.
pub fn run_plugin_ls(json: bool) -> Result<()> {
    let report = collect_plugin_list_report()?;
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    print!("{}", format_plugin_ls_human(&report, Style::for_stdout(false)));
    Ok(())
}

/// Atomically copy `args.path` into `<ACCORD_HOME>/plugins/` as a validated `accord-engine-*`
/// binary and probe `--accord-capabilities`.
pub fn install_plugin(args: &PluginAddArgs) -> Result<PluginAddOutcome> {
    let meta = fs::metadata(&args.path).with_context(|| {
        format!(
            "plugin binary not found: {} (pass a valid executable path)",
            args.path.display()
        )
    })?;
    ensure!(
        meta.is_file(),
        "plugin source {} is not a regular file",
        args.path.display()
    );

    let raw_name = match args.name.as_deref() {
        Some(explicit) => explicit.to_string(),
        None => args
            .path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "cannot derive ASCII plugin name from {}; pass --name accord-engine-<name>",
                    args.path.display()
                )
            })?
            .to_string(),
    };
    let stem = normalize_plugin_stem(&raw_name)?;
    let filename = plugin_filename_for_stem(&stem);

    let plugins_dir = user_plugins_dir()?;
    fs::create_dir_all(&plugins_dir)
        .with_context(|| format!("failed to create plugins dir {}", plugins_dir.display()))?;
    let dest = plugins_dir.join(&filename);
    ensure!(
        dest.parent() == Some(plugins_dir.as_path()),
        "resolved plugin destination escaped plugins directory"
    );

    let same_file = dest.exists()
        && matches!(
            (fs::canonicalize(&args.path), fs::canonicalize(&dest)),
            (Ok(a), Ok(b)) if a == b
        );
    if dest.exists() && !args.force {
        bail!(
            "plugin `{stem}` already exists at {} (pass --force to replace it)",
            dest.display()
        );
    }

    if !same_file {
        atomic_copy_executable(&args.path, &plugins_dir, &dest)?;
    } else {
        set_executable_mode(&dest)?;
    }

    let discovered = probe_plugin_capabilities(&stem, &dest);
    Ok(PluginAddOutcome {
        name: stem,
        dest_path: dest,
        discovered,
    })
}

/// Execute `accord plugin add <PATH> [--name <NAME>] [--force]`.
pub fn run_plugin_add(args: PluginAddArgs) -> Result<()> {
    let outcome = install_plugin(&args)?;
    println!(
        "Installed plugin `{}` -> {}",
        outcome.name,
        outcome.dest_path.display()
    );
    if let Some(ref c) = outcome.discovered.capabilities {
        println!(
            "  Capabilities: protocol={} backends=[{}] archs=[{}] roles=[{}]",
            c.protocol,
            c.backends.join(", "),
            c.architectures.join(", "),
            c.roles.join(", ")
        );
    } else if let Some(ref note) = outcome.discovered.note {
        println!("  Capabilities: {note}");
    }
    Ok(())
}

/// Safely remove a plugin binary strictly inside `<ACCORD_HOME>/plugins/`.
pub fn remove_plugin(name: &str) -> Result<PathBuf> {
    let stem = normalize_plugin_stem(name)?;
    let plugins_dir = user_plugins_dir()?;
    if !plugins_dir.is_dir() {
        bail!(
            "plugin `{stem}` is not installed in {}",
            plugins_dir.display()
        );
    }

    #[cfg_attr(not(windows), allow(unused_mut))]
    let mut candidates = vec![plugins_dir.join(plugin_filename_for_stem(&stem))];
    #[cfg(windows)]
    {
        let bare = plugins_dir.join(&stem);
        if !candidates.contains(&bare) {
            candidates.push(bare);
        }
    }

    let canonical_plugins_dir = fs::canonicalize(&plugins_dir)
        .with_context(|| format!("failed to canonicalize {}", plugins_dir.display()))?;

    for cand in candidates {
        if cand.parent() != Some(plugins_dir.as_path()) {
            bail!("refusing to remove path outside {}", plugins_dir.display());
        }
        let Ok(meta) = fs::symlink_metadata(&cand) else {
            continue;
        };
        if meta.file_type().is_dir() {
            bail!("refusing to remove directory {}", cand.display());
        }
        // Double-check parent canonical path matches `<ACCORD_HOME>/plugins/`.
        if let Some(parent) = cand.parent() {
            let parent_canon = fs::canonicalize(parent).with_context(|| {
                format!("failed to verify parent directory {}", parent.display())
            })?;
            ensure!(
                parent_canon == canonical_plugins_dir,
                "refusing to remove file outside {}",
                plugins_dir.display()
            );
        }
        fs::remove_file(&cand)
            .with_context(|| format!("failed to remove plugin {}", cand.display()))?;
        return Ok(cand);
    }

    bail!(
        "plugin `{stem}` not found in {} (only plugins installed in `<ACCORD_HOME>/plugins/` can be removed with `accord plugin rm`)",
        plugins_dir.display()
    )
}

/// Execute `accord plugin rm <NAME>`.
pub fn run_plugin_rm(args: PluginRmArgs) -> Result<()> {
    let removed = remove_plugin(&args.name)?;
    println!("Removed plugin -> {}", removed.display());
    Ok(())
}

fn atomic_copy_executable(src: &Path, plugins_dir: &Path, dest: &Path) -> Result<()> {
    let mut reader = File::open(src)
        .with_context(|| format!("failed to open plugin source {}", src.display()))?;
    let pid = std::process::id();
    let mut tmp_path = PathBuf::new();
    let mut writer = None;
    for _ in 0..32 {
        let seq = PLUGIN_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let cand = plugins_dir.join(format!(".accord-plugin.tmp.{pid}.{seq}"));
        match OpenOptions::new().write(true).create_new(true).open(&cand) {
            Ok(f) => {
                tmp_path = cand;
                writer = Some(f);
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("failed to create temporary file {}", cand.display())
                });
            }
        }
    }
    let Some(mut out_file) = writer else {
        bail!(
            "failed to allocate temporary file inside {}",
            plugins_dir.display()
        );
    };

    let res = (|| -> Result<()> {
        io::copy(&mut reader, &mut out_file)
            .with_context(|| format!("failed to copy plugin from {}", src.display()))?;
        out_file.flush()?;
        out_file.sync_all()?;
        drop(out_file);
        set_executable_mode(&tmp_path)?;
        fs::rename(&tmp_path, dest).with_context(|| {
            format!(
                "failed to move plugin into place at {}",
                dest.display()
            )
        })?;
        Ok(())
    })();

    if res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    res
}

fn set_executable_mode(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o755))
            .with_context(|| format!("failed to chmod 0755 {}", path.display()))?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_temp_dir(tag: &str) -> PathBuf {
        let seq = PLUGIN_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "accord_plugin_cmd_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn normalize_plugin_stem_validates_prefixes_and_rejects_traversal() {
        assert_eq!(
            normalize_plugin_stem("accord-engine-example").unwrap(),
            "accord-engine-example"
        );
        assert_eq!(
            normalize_plugin_stem("accord-engine-example.exe").unwrap(),
            "accord-engine-example"
        );
        assert_eq!(
            normalize_plugin_stem("ACCORD-ENGINE-cpu.EXE").unwrap(),
            "accord-engine-cpu"
        );
        assert_eq!(normalize_plugin_stem("cpu").unwrap(), "accord-engine-cpu");
        assert_eq!(
            normalize_plugin_stem("my_backend.exe").unwrap(),
            "accord-engine-my_backend"
        );

        for bad in [
            "",
            "   ",
            "accord-engine-",
            "accord-engine-.exe",
            "../evil",
            "..\\evil",
            "foo/bar",
            "foo\\bar",
            "accord-engine-foo/../bar",
            ".hidden",
            "C:\\accord-engine-example.exe",
            "bad name",
            "bad;cmd",
            "accord-engine-foo.so",
            "accord-engine-foo.dll",
            "accord-engine-foo.dylib",
            "accord-engine-foo.pdb",
            "accord-engine-foo.d",
            &"a".repeat(65),
        ] {
            assert!(
                normalize_plugin_stem(bad).is_err(),
                "expected {bad:?} to be rejected"
            );
        }
    }

    #[test]
    fn plugin_add_ls_rm_roundtrip_and_outside_dir_protection() {
        let _guard = crate::ux_e2e_tests::ACCORD_HOME_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let root = make_temp_dir("roundtrip");
        let home = root.join("home");
        let staging = root.join("staging");
        fs::create_dir_all(&home).unwrap();
        fs::create_dir_all(&staging).unwrap();

        let prev_home = std::env::var_os("ACCORD_HOME");
        // SAFETY: serialized by ACCORD_HOME_LOCK.
        unsafe { std::env::set_var("ACCORD_HOME", &home) };

        let result = std::panic::catch_unwind(|| {
            // 1. Initially empty user plugins dir.
            let initial = collect_plugin_list_report().unwrap();
            assert_eq!(initial.plugins_dir, home.join("plugins").display().to_string());
            assert!(missing_plugin_hint().contains("accord plugin add"));

            // 2. Reject missing source file and directory source.
            assert!(
                install_plugin(&PluginAddArgs {
                    path: staging.join("does-not-exist"),
                    name: None,
                    force: false,
                })
                .is_err()
            );
            assert!(
                install_plugin(&PluginAddArgs {
                    path: staging.clone(),
                    name: Some("exp".into()),
                    force: false,
                })
                .is_err()
            );

            // 3. Add a plugin binary with auto-prefixing.
            let src_bin = staging.join("custom-demo");
            fs::write(&src_bin, b"dummy-plugin-bytes").unwrap();
            let added = install_plugin(&PluginAddArgs {
                path: src_bin.clone(),
                name: Some("demo".into()),
                force: false,
            })
            .unwrap();
            assert_eq!(added.name, "accord-engine-demo");
            assert!(added.dest_path.is_file());
            assert_eq!(added.dest_path.parent().unwrap(), home.join("plugins"));

            // 4. Duplicate add without --force fails; with --force replaces cleanly.
            assert!(
                install_plugin(&PluginAddArgs {
                    path: src_bin.clone(),
                    name: Some("accord-engine-demo".into()),
                    force: false,
                })
                .is_err()
            );
            fs::write(&src_bin, b"updated-plugin-bytes").unwrap();
            let replaced = install_plugin(&PluginAddArgs {
                path: src_bin.clone(),
                name: Some("accord-engine-demo".into()),
                force: true,
            })
            .unwrap();
            assert_eq!(fs::read(&replaced.dest_path).unwrap(), b"updated-plugin-bytes");

            // 5. `plugin ls` discovers the installed binary.
            let listed = collect_plugin_list_report().unwrap();
            assert!(
                listed.plugins.iter().any(|p| p.name == "accord-engine-demo"),
                "installed plugin must appear in plugin ls: {:?}",
                listed.plugins
            );

            // 6. `rm` rejects path traversal and never touches sibling files outside plugins/.
            let outside = home.join("local.toml");
            fs::write(&outside, b"[local]\n").unwrap();
            assert!(remove_plugin("../local.toml").is_err());
            assert!(remove_plugin("..\\local.toml").is_err());
            assert!(outside.is_file(), "file outside plugins/ must remain untouched");

            // 7. `rm` removes only the installed plugin inside `<ACCORD_HOME>/plugins/`.
            let removed = remove_plugin("demo").unwrap();
            assert_eq!(removed, replaced.dest_path);
            assert!(!replaced.dest_path.exists());
            assert!(outside.is_file());

            // 8. Removing an already-removed plugin fails cleanly.
            assert!(remove_plugin("accord-engine-demo").is_err());
        });

        // SAFETY: serialized by ACCORD_HOME_LOCK.
        unsafe {
            match prev_home {
                Some(v) => std::env::set_var("ACCORD_HOME", v),
                None => std::env::remove_var("ACCORD_HOME"),
            }
        }
        let _ = fs::remove_dir_all(&root);
        if let Err(e) = result {
            std::panic::resume_unwind(e);
        }
    }

    #[test]
    fn format_plugin_ls_wraps_long_arch_lists_and_respects_plain_vs_colored_style() {
        use crate::plugin_caps::PluginCapabilities;

        let report = PluginListReport {
            plugins_dir: "/opt/accord/plugins".into(),
            trusted_dirs: vec!["/opt/accord/plugins".into()],
            plugins: vec![DiscoveredPlugin {
                name: "accord-engine-llamacpp".into(),
                path: PathBuf::from("/opt/accord/plugins/accord-engine-llamacpp"),
                capabilities: Some(PluginCapabilities {
                    plugin: "accord-engine-llamacpp".into(),
                    protocol: "acrd-0.6".into(),
                    backends: vec!["cuda".into(), "vulkan".into(), "cpu".into()],
                    roles: vec!["head".into(), "stage".into(), "tail".into(), "expert".into()],
                    architectures: vec![
                        "llama".into(),
                        "qwen2".into(),
                        "qwen3".into(),
                        "qwen3moe".into(),
                        "qwen35moe".into(),
                        "deepseek2".into(),
                        "glm4moe".into(),
                        "gemma3".into(),
                        "mixtral".into(),
                    ],
                    drafters: vec!["none".into()],
                    modalities: vec!["text".into()],
                    virtual_slice: true,
                    head_output: false,
                    max_verify_rows: Some(16),
                    multi_device_backends: vec!["cuda".into()],
                    max_remote_experts: None,
                }),
                note: None,
            }],
        };

        let plain = format_plugin_ls_human(&report, Style::plain());
        assert!(!plain.contains('\x1b'));
        for line in plain.lines() {
            assert!(
                line.chars().count() <= 100,
                "plugin ls line exceeded 100 cols ({}): {line}",
                line.chars().count()
            );
        }
        assert!(plain.contains("accord-engine-llamacpp"));
        assert!(plain.contains("backends : cuda, vulkan, cpu"));

        let colored = format_plugin_ls_human(&report, Style::colored());
        assert!(colored.contains("\x1b[1mAccord Engine Plugins\x1b[0m"));
    }
}
