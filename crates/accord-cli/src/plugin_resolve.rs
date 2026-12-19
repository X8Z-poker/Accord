//! Engine-neutral external inference plugin discovery and capability-based selection.
//!
//! Input: optional explicit `--engine` binary path, `[islands.<id>].engine` / `[local].engine`
//! preference names, model architecture string, and optional backend filter.
//! Output: resolved executable [`PathBuf`] (plus optional probed [`PluginCapabilities`]).
//! Invariants: explicit `--engine <path>` always takes top precedence; plugin names are validated
//! with `accord_config::is_valid_engine_name` (no path traversal or arbitrary non-plugin binaries);
//! trusted directories (`exe_dir`, `<ACCORD_HOME>/plugins/`) are searched before `PATH`.

use crate::keystore::accord_data_dir;
use anyhow::{Result, bail, ensure};
use std::fs;
use std::path::{Path, PathBuf};

/// File extensions that must never be treated as executable `accord-engine-*` plugins on
/// non-Windows platforms (shared libraries, debug symbols, and compiler dependency files).
pub(crate) const NON_WINDOWS_FORBIDDEN_PLUGIN_EXTS: &[&str] =
    &[".so", ".dll", ".dylib", ".pdb", ".d"];

/// Return `true` when `lower_name` ends with a forbidden non-Windows plugin extension.
pub(crate) fn has_forbidden_non_windows_plugin_ext(lower_name: &str) -> bool {
    NON_WINDOWS_FORBIDDEN_PLUGIN_EXTS
        .iter()
        .any(|ext| lower_name.ends_with(ext))
}

fn is_engine_plugin_filename(path: &Path) -> bool {
    let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = fname.to_ascii_lowercase();
    if !lower.starts_with("accord-engine-") || lower.len() <= "accord-engine-".len() {
        return false;
    }
    #[cfg(windows)]
    {
        lower.ends_with(".exe") && lower.len() > "accord-engine-.exe".len()
    }
    #[cfg(not(windows))]
    {
        !has_forbidden_non_windows_plugin_ext(&lower)
    }
}

fn find_first_plugin_in_dir(dir: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    let mut cands: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && is_engine_plugin_filename(p))
        .collect();
    cands.sort();
    cands.into_iter().next()
}

/// Auto-discover an external `accord-engine-*` stage plugin binary (engine-neutral):
/// 1. Explicit `--engine-bin` path (errors immediately if missing),
/// 2. `ACCORD_ENGINE_BIN` environment variable (if set and exists),
/// 3. Directory containing the running `accord` executable (`accord-engine-*`, sorted),
/// 4. `<accord_data_dir>/plugins/` (`accord-engine-*`, sorted),
/// 5. `PATH` lookup (`accord-engine-*`, sorted per directory).
pub fn discover_engine_bin(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        ensure!(
            p.is_file(),
            "configured --engine-bin {} does not exist",
            p.display()
        );
        return Ok(p.to_path_buf());
    }

    if let Some(env_bin) = std::env::var_os("ACCORD_ENGINE_BIN")
        && !env_bin.is_empty()
    {
        let p = PathBuf::from(env_bin);
        if p.is_file() {
            return Ok(p);
        }
    }

    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
        && let Some(p) = find_first_plugin_in_dir(exe_dir)
    {
        return Ok(p);
    }

    if let Ok(data_dir) = accord_data_dir() {
        let plugins_dir = data_dir.join("plugins");
        if let Some(p) = find_first_plugin_in_dir(&plugins_dir) {
            return Ok(p);
        }
    }

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            if let Some(p) = find_first_plugin_in_dir(&dir) {
                return Ok(p);
            }
        }
    }

    bail!(
        "could not find an Accord stage engine plugin (`accord-engine-*`). \
         Place any ACRD engine plugin next to `accord`, inside `<ACCORD_HOME>/plugins/`, \
         on your `PATH`, or pass `--engine <PATH>`"
    )
}

/// Resolve a declaratively selected stage engine plugin binary (from `[islands.<id>].engine`
/// or `[local].engine`), with explicit CLI `--engine <path>` taking top precedence and fallback
/// to [`discover_engine_bin`] when both are unset.
pub fn discover_named_engine_bin(
    explicit: Option<&Path>,
    preferred_name: Option<&str>,
) -> Result<PathBuf> {
    let preferred = preferred_name.map(str::trim).filter(|s| !s.is_empty());
    if let Some(name) = preferred {
        ensure!(
            accord_config::is_valid_engine_name(name),
            "invalid engine plugin name {name:?} (must be a single ASCII binary name without path separators)"
        );
    }

    if let Some(p) = explicit {
        ensure!(
            p.is_file(),
            "configured --engine-bin {} does not exist",
            p.display()
        );
        return Ok(p.to_path_buf());
    }

    let Some(name) = preferred else {
        return discover_engine_bin(None);
    };

    let mut cands: Vec<String> = Vec::with_capacity(2);
    #[cfg(windows)]
    if !name.to_ascii_lowercase().ends_with(".exe") {
        cands.push(format!("{name}.exe"));
    }
    cands.push(name.to_string());

    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        for cand in &cands {
            let p = exe_dir.join(cand);
            if p.is_file() {
                return Ok(p);
            }
        }
    }

    if let Ok(data_dir) = accord_data_dir() {
        let plugins_dir = data_dir.join("plugins");
        for cand in &cands {
            let p = plugins_dir.join(cand);
            if p.is_file() {
                return Ok(p);
            }
        }
    }

    if let Some(path_var) = std::env::var_os("PATH") {
        let dirs: Vec<PathBuf> = std::env::split_paths(&path_var).collect();
        for cand in &cands {
            for dir in &dirs {
                let p = dir.join(cand);
                if p.is_file() {
                    return Ok(p);
                }
            }
        }
    }

    bail!(
        "could not find requested Accord engine plugin `{name}`. \
         Place `{name}` next to `accord`, inside `<ACCORD_HOME>/plugins/`, or on `PATH`"
    )
}

/// Resolve a stage engine plugin binary strictly in precedence order:
/// `CLI --engine` > `[islands.<id>].engine` > `[local].engine` > auto-discovery.
pub fn resolve_engine_with_precedence(
    cli_engine: Option<&Path>,
    island_engine: Option<&str>,
    local_engine: Option<&str>,
) -> Result<PathBuf> {
    let island = island_engine.map(str::trim).filter(|s| !s.is_empty());
    let local = local_engine
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"));
    if let Some(p) = cli_engine {
        if let Some(name) = island {
            ensure!(
                accord_config::is_valid_engine_name(name),
                "invalid engine plugin name {name:?} (must be a single ASCII binary name without path separators)"
            );
        }
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        if let Some(raw) = p.to_str()
            && accord_config::is_valid_engine_name(raw)
        {
            return discover_named_engine_bin(None, Some(raw));
        }
        return discover_named_engine_bin(Some(p), None);
    }
    if let Some(name) = island {
        return discover_named_engine_bin(None, Some(name));
    }
    if let Some(loc) = local {
        let loc_path = Path::new(loc);
        if loc_path.is_file() {
            return Ok(loc_path.to_path_buf());
        }
        return discover_named_engine_bin(None, Some(loc));
    }
    discover_engine_bin(None)
}

/// Resolve an engine binary and its probed [`crate::plugin_caps::PluginCapabilities`] for a
/// specific model `arch` and optional `backend`:
/// - Explicit selection (`CLI --engine` > `[islands.<id>].engine` > `[local].engine`) is always
///   honored; if its self-declared `architectures` excludes `arch`, fails early with a clear
///   suggestion listing any installed compatible plugin.
/// - Under `engine = "auto"`, scans trusted plugin directories (`exe_dir` and `<ACCORD_HOME>/plugins/`)
///   and picks a plugin declaring support for `arch` (and `backend`), falling back to
///   [`discover_engine_bin`] only when no plugin in trusted directories advertises capabilities.
pub fn resolve_engine_for_model(
    cli_engine: Option<&Path>,
    island_engine: Option<&str>,
    local_engine: Option<&str>,
    arch: &str,
    backend: Option<&str>,
) -> Result<(PathBuf, Option<crate::plugin_caps::PluginCapabilities>)> {
    let has_explicit = cli_engine.is_some()
        || island_engine.map(str::trim).is_some_and(|s| !s.is_empty())
        || local_engine
            .map(str::trim)
            .is_some_and(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"));

    if has_explicit {
        let bin = resolve_engine_with_precedence(cli_engine, island_engine, local_engine)?;
        let stem = bin
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("accord-engine");
        let caps = crate::plugin_caps::probe_plugin_capabilities(stem, &bin).capabilities;
        if let Some(ref c) = caps
            && !crate::plugin_caps::plugin_supports_arch(c, arch)
        {
            let trusted = crate::plugin_caps::discover_trusted_plugins();
            let alts = crate::plugin_caps::plugins_supporting_arch(&trusted, arch);
            if alts.is_empty() {
                bail!(
                    "selected engine `{stem}` does not support model architecture {arch:?} \
                     (supported: {:?})",
                    c.architectures
                );
            }
            bail!(
                "selected engine `{stem}` does not support model architecture {arch:?} \
                 (supported: {:?}); installed compatible plugin(s): {} (pass `--engine {}`)",
                c.architectures,
                alts.join(", "),
                alts[0]
            );
        }
        return Ok((bin, caps));
    }

    if let Some(env_bin) = std::env::var_os("ACCORD_ENGINE_BIN")
        && !env_bin.is_empty()
    {
        let p = PathBuf::from(env_bin);
        if p.is_file() {
            let stem = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("accord-engine");
            let caps = crate::plugin_caps::probe_plugin_capabilities(stem, &p).capabilities;
            return Ok((p, caps));
        }
    }

    let trusted = crate::plugin_caps::discover_trusted_plugins();

    match crate::plugin_caps::select_compatible_plugin(&trusted, arch, backend) {
        crate::plugin_caps::AutoPluginSelection::Single(picked) => {
            return Ok((picked.path.clone(), picked.capabilities.clone()));
        }
        crate::plugin_caps::AutoPluginSelection::Ambiguous(cands) => {
            let names: Vec<&str> = cands.iter().map(|p| p.name.as_str()).collect();
            let details: Vec<String> = cands
                .iter()
                .map(|p| {
                    let c = p.capabilities.as_ref().unwrap();
                    format!(
                        "{} (backends={:?}, drafters={:?})",
                        p.name, c.backends, c.drafters
                    )
                })
                .collect();
            bail!(
                "multiple installed Accord engine plugins support architecture {arch:?} with backend {:?} \
                 (`engine = \"auto\"` is fail-closed when multiple plugins match): {}; \
                 select one explicitly with `--engine {}` or set `engine = \"{}\"` in `cluster.toml` \
                 under `[local]` or `[islands.<id>]` (run `accord plugin ls` to inspect installed plugins, \
                 such as an MIT-licensed `accord-engine-*` plugin)",
                backend.unwrap_or("auto"),
                details.join("; "),
                names[0],
                names[0]
            );
        }
        crate::plugin_caps::AutoPluginSelection::None => {}
    }

    let probed_with_caps: Vec<&crate::plugin_caps::DiscoveredPlugin> = trusted
        .iter()
        .filter(|p| p.capabilities.is_some())
        .collect();
    if !probed_with_caps.is_empty() {
        let summary: Vec<String> = probed_with_caps
            .iter()
            .map(|p| {
                let c = p.capabilities.as_ref().unwrap();
                format!(
                    "{} (backends={:?}, arch={:?})",
                    p.name, c.backends, c.architectures
                )
            })
            .collect();
        bail!(
            "no installed Accord engine plugin supports architecture {arch:?} with backend {:?}; \
             installed plugins: {}",
            backend.unwrap_or("auto"),
            summary.join("; ")
        );
    }

    let bin = discover_engine_bin(None)?;
    if let Some(existing) = trusted.iter().find(|p| p.path == bin) {
        return Ok((bin, existing.capabilities.clone()));
    }
    let stem = bin
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("accord-engine");
    let caps = crate::plugin_caps::probe_plugin_capabilities(stem, &bin).capabilities;
    Ok((bin, caps))
}

/// Resolve an engine plugin binary capable of running `--accord-expert-worker` for `backend`.
///
/// - Explicit selection (`cli_engine` > `island_engine` > non-auto `local_engine`) is honored and
///   verified against probed capabilities (`roles` contains `"expert"` and `backend` is supported)
///   whenever the binary exposes `--accord-capabilities`.
/// - Under `auto`, scans trusted plugin directories via [`crate::plugin_caps::select_compatible_expert_plugin`]
///   without filtering by model `architectures` and fails closed on `Ambiguous` or `None`.
pub fn resolve_expert_engine_bin(
    cli_engine: Option<&Path>,
    island_engine: Option<&str>,
    local_engine: Option<&str>,
    backend: Option<&str>,
) -> Result<PathBuf> {
    let has_explicit = cli_engine.is_some()
        || island_engine.map(str::trim).is_some_and(|s| !s.is_empty())
        || local_engine
            .map(str::trim)
            .is_some_and(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"));

    if has_explicit {
        let bin = resolve_engine_with_precedence(cli_engine, island_engine, local_engine)?;
        let stem = bin
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("accord-engine");
        let caps = crate::plugin_caps::probe_plugin_capabilities(stem, &bin).capabilities;
        if let Some(ref c) = caps {
            ensure!(
                crate::plugin_caps::plugin_supports_role(c, "expert"),
                "selected engine `{stem}` does not declare \"expert\" role support (roles: {:?})",
                c.roles
            );
            ensure!(
                crate::plugin_caps::plugin_supports_backend(c, backend),
                "selected engine `{stem}` does not support expert backend {:?} (supported: {:?})",
                backend.unwrap_or("auto"),
                c.backends
            );
        }
        return Ok(bin);
    }

    if let Some(env_bin) = std::env::var_os("ACCORD_ENGINE_BIN")
        && !env_bin.is_empty()
    {
        let p = PathBuf::from(env_bin);
        if p.is_file() {
            let stem = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("accord-engine");
            let caps = crate::plugin_caps::probe_plugin_capabilities(stem, &p).capabilities;
            if let Some(ref c) = caps {
                ensure!(
                    crate::plugin_caps::plugin_supports_role(c, "expert"),
                    "ACCORD_ENGINE_BIN `{stem}` does not declare \"expert\" role support (roles: {:?})",
                    c.roles
                );
                ensure!(
                    crate::plugin_caps::plugin_supports_backend(c, backend),
                    "ACCORD_ENGINE_BIN `{stem}` does not support expert backend {:?} (supported: {:?})",
                    backend.unwrap_or("auto"),
                    c.backends
                );
            }
            return Ok(p);
        }
    }

    let trusted = crate::plugin_caps::discover_trusted_plugins();
    match crate::plugin_caps::select_compatible_expert_plugin(&trusted, backend) {
        crate::plugin_caps::AutoPluginSelection::Single(picked) => Ok(picked.path.clone()),
        crate::plugin_caps::AutoPluginSelection::Ambiguous(cands) => {
            let names: Vec<&str> = cands.iter().map(|p| p.name.as_str()).collect();
            let details: Vec<String> = cands
                .iter()
                .map(|p| {
                    let c = p.capabilities.as_ref().unwrap();
                    format!("{} (backends={:?}, roles={:?})", p.name, c.backends, c.roles)
                })
                .collect();
            bail!(
                "multiple installed Accord engine plugins support the \"expert\" role with backend {:?} \
                 (`engine = \"auto\"` is fail-closed when multiple plugins match): {}; \
                 select one explicitly with `--engine {}` or set `engine = \"{}\"` in `cluster.toml` \
                 under `[islands.<id>]` or `[local]` (run `accord plugin ls` to inspect installed plugins, \
                 such as an MIT-licensed `accord-engine-*` plugin)",
                backend.unwrap_or("auto"),
                details.join("; "),
                names[0],
                names[0]
            );
        }
        crate::plugin_caps::AutoPluginSelection::None => {
            let summary: Vec<String> = trusted
                .iter()
                .filter_map(|p| {
                    let c = p.capabilities.as_ref()?;
                    Some(format!("{} (backends={:?}, roles={:?})", p.name, c.backends, c.roles))
                })
                .collect();
            if summary.is_empty() {
                bail!(
                    "no installed Accord engine plugin declares \"expert\" role support for backend {:?}; \
                     install an Expert Fabric compatible plugin in `<ACCORD_HOME>/plugins/` or pass `--engine <PATH>`",
                    backend.unwrap_or("auto")
                );
            }
            bail!(
                "no installed Accord engine plugin declares \"expert\" role support for backend {:?}; \
                 installed plugins: {}",
                backend.unwrap_or("auto"),
                summary.join("; ")
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    #[test]
    fn discover_named_engine_bin_prioritizes_explicit_path_resolves_plugins_and_rejects_traversal() {
        let _guard = crate::ux_e2e_tests::ACCORD_HOME_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!(
            "accord_engine_sel_{}_{}",
            std::process::id(),
            TEST_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        let plugins_dir = dir.join("plugins");
        fs::create_dir_all(&plugins_dir).unwrap();

        #[cfg(windows)]
        let (exp_name, cpu_name) = ("accord-engine-example.exe", "accord-engine-cpu.exe");
        #[cfg(not(windows))]
        let (exp_name, cpu_name) = ("accord-engine-example", "accord-engine-cpu");

        let custom_bin = dir.join("custom-engine-bin");
        let cpu_bin = plugins_dir.join(cpu_name);
        let exp_bin = plugins_dir.join(exp_name);
        fs::write(&custom_bin, b"custom").unwrap();
        fs::write(&cpu_bin, b"cpu").unwrap();
        fs::write(&exp_bin, b"exp").unwrap();

        let prev_home = std::env::var_os("ACCORD_HOME");
        // SAFETY: serialized by ACCORD_HOME_LOCK.
        unsafe { std::env::set_var("ACCORD_HOME", &dir) };

        assert_eq!(
            discover_named_engine_bin(Some(&custom_bin), None).unwrap(),
            custom_bin
        );
        assert_eq!(
            discover_named_engine_bin(Some(&custom_bin), Some("accord-engine-cpu")).unwrap(),
            custom_bin
        );
        assert_eq!(
            discover_named_engine_bin(Some(&custom_bin), Some("accord-engine-nonexistent-xyz"))
                .unwrap(),
            custom_bin
        );
        let missing = dir.join("missing-engine");
        assert!(discover_named_engine_bin(Some(&missing), Some("accord-engine-cpu")).is_err());

        assert_eq!(
            discover_named_engine_bin(None, Some("accord-engine-cpu")).unwrap(),
            cpu_bin
        );
        assert_eq!(
            discover_named_engine_bin(None, Some("accord-engine-example")).unwrap(),
            exp_bin
        );
        assert!(discover_named_engine_bin(None, Some("accord-engine-nonexistent-xyz")).is_err());

        for bad in ["../sh", "cmd", "sh", "python", "calc.exe"] {
            assert!(discover_named_engine_bin(Some(&custom_bin), Some(bad)).is_err());
            assert!(discover_named_engine_bin(None, Some(bad)).is_err());
        }

        assert_eq!(
            resolve_engine_with_precedence(
                Some(&custom_bin),
                Some("accord-engine-example"),
                Some("accord-engine-cpu"),
            )
            .unwrap(),
            custom_bin
        );
        assert_eq!(
            resolve_engine_with_precedence(
                Some(Path::new("accord-engine-cpu")),
                Some("accord-engine-example"),
                Some("accord-engine-example"),
            )
            .unwrap(),
            cpu_bin
        );
        assert_eq!(
            resolve_engine_with_precedence(
                None,
                Some("accord-engine-example"),
                Some("accord-engine-cpu"),
            )
            .unwrap(),
            exp_bin
        );
        assert_eq!(
            resolve_engine_with_precedence(None, None, Some("accord-engine-cpu")).unwrap(),
            cpu_bin
        );
        assert_eq!(
            resolve_engine_with_precedence(None, None, Some(&custom_bin.to_string_lossy()))
                .unwrap(),
            custom_bin
        );
        assert!(
            resolve_engine_with_precedence(
                Some(&custom_bin),
                Some("../sh"),
                Some("accord-engine-cpu"),
            )
            .is_err()
        );

        let _ = fs::remove_file(&cpu_bin);
        let _ = fs::remove_file(&exp_bin);
        #[cfg(windows)]
        let custom_plugin = plugins_dir.join("accord-engine-zeta.exe");
        #[cfg(not(windows))]
        let custom_plugin = plugins_dir.join("accord-engine-zeta");
        fs::write(&custom_plugin, b"zeta").unwrap();
        assert_eq!(discover_engine_bin(None).unwrap(), custom_plugin);

        if let Some(prev) = prev_home {
            unsafe { std::env::set_var("ACCORD_HOME", prev) };
        } else {
            unsafe { std::env::remove_var("ACCORD_HOME") };
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
