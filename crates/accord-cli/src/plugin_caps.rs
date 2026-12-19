//! Trusted-directory engine plugin discovery and `--accord-capabilities` JSON probe.
//!
//! Only probes binaries inside the `accord` executable directory and `<ACCORD_HOME>/plugins/`
//! (never executes untrusted binaries from arbitrary `PATH` entries during discovery).

use crate::keystore::accord_data_dir;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

const CAPS_PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_CAPS_STDOUT_BYTES: usize = 64 * 1024;
const MAX_CAPS_CACHE_ENTRIES: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CapsCacheKey {
    canonical_path: PathBuf,
    len: u64,
    modified: SystemTime,
}

#[derive(Clone)]
struct CachedCaps {
    capabilities: Option<PluginCapabilities>,
    note: Option<String>,
    last_used: u64,
}

struct CapsCache {
    entries: HashMap<CapsCacheKey, CachedCaps>,
    next_seq: u64,
    max_entries: usize,
}

impl CapsCache {
    fn new(max_entries: usize) -> Self {
        Self { entries: HashMap::new(), next_seq: 0, max_entries }
    }

    fn get(&mut self, key: &CapsCacheKey) -> Option<(Option<PluginCapabilities>, Option<String>)> {
        let entry = self.entries.get_mut(key)?;
        self.next_seq = self.next_seq.wrapping_add(1);
        entry.last_used = self.next_seq;
        Some((entry.capabilities.clone(), entry.note.clone()))
    }

    fn insert(&mut self, key: CapsCacheKey, capabilities: Option<PluginCapabilities>, note: Option<String>) {
        if self.max_entries == 0 {
            return;
        }
        if !self.entries.contains_key(&key)
            && self.entries.len() >= self.max_entries
            && let Some(oldest) = self.entries.iter().min_by_key(|(_, v)| v.last_used).map(|(k, _)| k.clone())
        {
            self.entries.remove(&oldest);
        }
        self.next_seq = self.next_seq.wrapping_add(1);
        self.entries.insert(key, CachedCaps { capabilities, note, last_used: self.next_seq });
    }
}

fn caps_cache() -> &'static Mutex<CapsCache> {
    static CACHE: OnceLock<Mutex<CapsCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(CapsCache::new(MAX_CAPS_CACHE_ENTRIES)))
}

fn caps_cache_key(path: &Path) -> Option<CapsCacheKey> {
    let meta = fs::metadata(path).ok()?;
    let modified = meta.modified().ok()?;
    let canonical_path = fs::canonicalize(path).ok()?;
    Some(CapsCacheKey { canonical_path, len: meta.len(), modified })
}

/// Self-declared capability manifest emitted by `<plugin> --accord-capabilities`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginCapabilities {
    pub plugin: String,
    #[serde(default)]
    pub protocol: String,
    #[serde(default)]
    pub backends: Vec<String>,
    #[serde(default)]
    pub roles: Vec<String>,
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub drafters: Vec<String>,
    #[serde(default)]
    pub modalities: Vec<String>,
    #[serde(default)]
    pub virtual_slice: bool,
    /// Whether this engine plugin supports same-process `HeadOutput` (`--head-output` on Stage 0).
    #[serde(default)]
    pub head_output: bool,
    /// Optional upper bound on speculative verify rows supported by this engine plugin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_verify_rows: Option<u32>,
    /// Backends that support coalescing multiple same-host GPUs into a single worker process.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub multi_device_backends: Vec<String>,
    /// Optional upper bound on concurrent remote `role = "expert"` islands supported by this host
    /// engine plugin (`None` when not explicitly declared).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_remote_experts: Option<u32>,
}

/// Discovered plugin binary and optional `--accord-capabilities` payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredPlugin {
    pub name: String,
    pub path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<PluginCapabilities>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Scan trusted plugin directories (`exe_dir` and `<ACCORD_HOME>/plugins/`) for `accord-engine-*`
/// binaries and query `--accord-capabilities` with a bounded timeout.
pub fn discover_trusted_plugins() -> Vec<DiscoveredPlugin> {
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        dirs.push(dir.to_path_buf());
    }
    if let Ok(data_dir) = accord_data_dir() {
        dirs.push(data_dir.join("plugins"));
    }
    discover_plugins_in_dirs(&dirs)
}

/// Scan explicit directories for `accord-engine-*` binaries and probe them in parallel while
/// preserving deterministic sorted order.
pub fn discover_plugins_in_dirs(dirs: &[PathBuf]) -> Vec<DiscoveredPlugin> {
    let mut seen_names = BTreeSet::new();
    let mut candidates: Vec<(String, PathBuf)> = Vec::new();
    for dir in dirs {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        let mut files: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file())
            .collect();
        files.sort();
        for path in files {
            let Some(stem) = plugin_stem_if_candidate(&path) else {
                continue;
            };
            if !seen_names.insert(stem.to_ascii_lowercase()) {
                continue;
            }
            candidates.push((stem, path));
        }
    }
    if candidates.len() <= 1 {
        return candidates
            .into_iter()
            .map(|(stem, path)| probe_plugin_capabilities(&stem, &path))
            .collect();
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = candidates
            .iter()
            .map(|(stem, path)| scope.spawn(move || probe_plugin_capabilities(stem, path)))
            .collect();
        handles
            .into_iter()
            .filter_map(|h| h.join().ok())
            .collect()
    })
}

fn plugin_stem_if_candidate(path: &Path) -> Option<String> {
    let fname = path.file_name()?.to_str()?;
    let lower = fname.to_ascii_lowercase();
    if !lower.starts_with("accord-engine-") {
        return None;
    }
    #[cfg(windows)]
    {
        if lower.ends_with(".exe") {
            Some(fname[..fname.len() - 4].to_string())
        } else {
            None
        }
    }
    #[cfg(not(windows))]
    {
        if crate::plugin_resolve::has_forbidden_non_windows_plugin_ext(&lower) {
            return None;
        }
        Some(fname.to_string())
    }
}

/// Invoke `<path> --accord-capabilities` with a bounded timeout and parse its JSON output.
/// Results are cached in memory by canonical path, file size, and mtime so unchanged binaries
/// are not re-spawned across repeated discovery calls or status probes.
pub fn probe_plugin_capabilities(name: &str, path: &Path) -> DiscoveredPlugin {
    probe_plugin_capabilities_with(caps_cache(), name, path, probe_plugin_capabilities_uncached)
}

fn probe_plugin_capabilities_with<F>(
    cache: &Mutex<CapsCache>,
    name: &str,
    path: &Path,
    probe_fn: F,
) -> DiscoveredPlugin
where
    F: FnOnce(&str, &Path) -> (DiscoveredPlugin, bool),
{
    let key = caps_cache_key(path);
    if let Some(ref k) = key
        && let Some((capabilities, note)) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(k)
    {
        return DiscoveredPlugin {
            name: name.to_string(),
            path: path.to_path_buf(),
            capabilities,
            note,
        };
    }
    let (discovered, cacheable) = probe_fn(name, path);
    if cacheable && let Some(k) = key {
        cache.lock().unwrap_or_else(|e| e.into_inner()).insert(
            k,
            discovered.capabilities.clone(),
            discovered.note.clone(),
        );
    }
    discovered
}

fn discovered_note(name: &str, path: &Path, note: impl Into<String>) -> DiscoveredPlugin {
    DiscoveredPlugin { name: name.to_string(), path: path.to_path_buf(), capabilities: None, note: Some(note.into()) }
}

fn probe_plugin_capabilities_uncached(name: &str, path: &Path) -> (DiscoveredPlugin, bool) {
    let mut cmd = Command::new(path);
    cmd.arg("--accord-capabilities")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return (discovered_note(name, path, format!("failed to spawn: {e}")), false),
    };

    let mut stdout = child.stdout.take();
    let reader = std::thread::spawn(move || -> Vec<u8> {
        use std::io::Read;
        let mut buf = Vec::new();
        let Some(mut pipe) = stdout.take() else { return buf };
        let mut chunk = [0u8; 4096];
        while buf.len() < MAX_CAPS_STDOUT_BYTES {
            match pipe.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => buf.extend_from_slice(&chunk[..n.min(MAX_CAPS_STDOUT_BYTES - buf.len())]),
            }
        }
        buf
    });

    let deadline = Instant::now() + CAPS_PROBE_TIMEOUT;
    let exit_status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return (discovered_note(name, path, "capabilities probe timed out"), false);
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return (discovered_note(name, path, format!("wait error: {e}")), false);
            }
        }
    };

    if !exit_status.success() {
        return (discovered_note(name, path, "legacy plugin (no --accord-capabilities)"), true);
    }

    let bytes = reader.join().unwrap_or_default();
    let text = String::from_utf8_lossy(&bytes);
    match serde_json::from_str::<PluginCapabilities>(text.trim()) {
        Ok(caps) => (
            DiscoveredPlugin { name: name.to_string(), path: path.to_path_buf(), capabilities: Some(caps), note: None },
            true,
        ),
        Err(_) => (discovered_note(name, path, "legacy plugin (non-JSON --accord-capabilities)"), true),
    }
}

/// Return names of discovered plugins that explicitly declare support for `arch`.
pub fn plugins_supporting_arch(plugins: &[DiscoveredPlugin], arch: &str) -> Vec<String> {
    let target = arch.trim().to_ascii_lowercase();
    plugins
        .iter()
        .filter_map(|p| {
            let caps = p.capabilities.as_ref()?;
            if plugin_supports_arch(caps, &target) {
                Some(p.name.clone())
            } else {
                None
            }
        })
        .collect()
}

/// Returns true when `caps` declares support for `arch` (or leaves `architectures` empty).
pub fn plugin_supports_arch(caps: &PluginCapabilities, arch: &str) -> bool {
    let target = arch.trim();
    if target.is_empty() || caps.architectures.is_empty() {
        return true;
    }
    caps.architectures
        .iter()
        .any(|a| a.trim().eq_ignore_ascii_case(target))
}

/// Returns true when `caps` declares support for `backend` (`None`/`"auto"` always match).
pub fn plugin_supports_backend(caps: &PluginCapabilities, backend: Option<&str>) -> bool {
    let Some(req) = backend
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
    else {
        return true;
    };
    if caps.backends.is_empty() {
        return true;
    }
    caps.backends
        .iter()
        .any(|b| b.trim().eq_ignore_ascii_case(req))
}

/// Returns true when `caps` explicitly declares that `backend` supports coalescing multiple
/// same-host GPUs into one worker process.
pub fn plugin_supports_multi_device_backend(caps: &PluginCapabilities, backend: &str) -> bool {
    let req = backend.trim();
    if req.is_empty() || req.eq_ignore_ascii_case("auto") {
        return false;
    }
    caps.multi_device_backends
        .iter()
        .any(|b| b.trim().eq_ignore_ascii_case(req))
}

/// Returns true when `caps` declares support for `drafter` (e.g. `"dflash2"`, `"mtp"`).
pub fn plugin_supports_drafter(caps: &PluginCapabilities, drafter: &str) -> bool {
    let req = drafter.trim();
    if req.is_empty() || req.eq_ignore_ascii_case("none") {
        return true;
    }
    caps.drafters
        .iter()
        .any(|d| d.trim().eq_ignore_ascii_case(req))
}

/// Returns true when `caps` explicitly declares support for `role` (case-insensitive, e.g. `"expert"`).
pub fn plugin_supports_role(caps: &PluginCapabilities, role: &str) -> bool {
    let target = role.trim();
    if target.is_empty() {
        return false;
    }
    caps.roles
        .iter()
        .any(|r| r.trim().eq_ignore_ascii_case(target))
}

/// Outcome of capability-driven `engine = "auto"` plugin selection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AutoPluginSelection<'a> {
    /// Exactly one compatible plugin matched in the highest capability tier.
    Single(&'a DiscoveredPlugin),
    /// Multiple compatible plugins matched in the same tier; caller must disambiguate explicitly.
    Ambiguous(Vec<&'a DiscoveredPlugin>),
    /// No plugin with capability metadata matched `arch` and `backend`.
    None,
}

/// Select an engine-neutral plugin matching `arch` and optional `backend` without alphabetical
/// tie-breaking.
///
/// Selection rules:
/// 1. Filter to plugins that advertise non-empty `architectures` matching `arch` and `backend`.
/// 2. If any match advertises `virtual_slice = true`, narrow to those modern virtual-slice plugins.
/// 3. Return `Single` only when exactly one candidate remains; otherwise return `Ambiguous` (sorted
///    by name for deterministic diagnostics) so the operator can choose via `--engine` or config.
pub fn select_compatible_plugin<'a>(
    plugins: &'a [DiscoveredPlugin],
    arch: &str,
    backend: Option<&str>,
) -> AutoPluginSelection<'a> {
    let mut matches: Vec<&DiscoveredPlugin> = plugins
        .iter()
        .filter(|p| {
            let Some(caps) = p.capabilities.as_ref() else {
                return false;
            };
            !caps.architectures.is_empty()
                && plugin_supports_arch(caps, arch)
                && plugin_supports_backend(caps, backend)
        })
        .collect();
    if matches.is_empty() {
        return AutoPluginSelection::None;
    }
    let has_virtual_slice = matches
        .iter()
        .any(|p| p.capabilities.as_ref().is_some_and(|c| c.virtual_slice));
    if has_virtual_slice {
        matches.retain(|p| p.capabilities.as_ref().is_some_and(|c| c.virtual_slice));
    }
    matches.sort_by(|a, b| a.name.cmp(&b.name));
    if matches.len() == 1 {
        AutoPluginSelection::Single(matches[0])
    } else {
        AutoPluginSelection::Ambiguous(matches)
    }
}

/// Select an engine-neutral plugin advertising the `"expert"` role and optional `backend`
/// without filtering by `architectures` or tie-breaking alphabetically.
pub fn select_compatible_expert_plugin<'a>(
    plugins: &'a [DiscoveredPlugin],
    backend: Option<&str>,
) -> AutoPluginSelection<'a> {
    let mut matches: Vec<&DiscoveredPlugin> = plugins
        .iter()
        .filter(|p| {
            let Some(caps) = p.capabilities.as_ref() else {
                return false;
            };
            plugin_supports_role(caps, "expert") && plugin_supports_backend(caps, backend)
        })
        .collect();
    if matches.is_empty() {
        return AutoPluginSelection::None;
    }
    matches.sort_by(|a, b| a.name.cmp(&b.name));
    if matches.len() == 1 {
        AutoPluginSelection::Single(matches[0])
    } else {
        AutoPluginSelection::Ambiguous(matches)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_capabilities_json_and_matches_architectures() {
        let raw = r#"{
            "plugin": "accord-engine-cpu",
            "protocol": "acrd-v1",
            "backends": ["cpu"],
            "roles": ["stage", "tail"],
            "architectures": ["qwen4exp", "qwen35moe"],
            "drafters": ["none"],
            "modalities": ["text"]
        }"#;
        let caps: PluginCapabilities = serde_json::from_str(raw).unwrap();
        let list = vec![
            DiscoveredPlugin {
                name: "accord-engine-cpu".into(),
                path: PathBuf::from("accord-engine-cpu"),
                capabilities: Some(caps),
                note: None,
            },
            DiscoveredPlugin {
                name: "accord-engine-legacy".into(),
                path: PathBuf::from("accord-engine-legacy"),
                capabilities: None,
                note: Some("legacy".into()),
            },
        ];
        assert_eq!(
            plugins_supporting_arch(&list, "qwen4exp"),
            vec!["accord-engine-cpu".to_string()]
        );
        assert!(plugins_supporting_arch(&list, "deepseek2").is_empty());
    }

    #[test]
    fn select_compatible_plugin_matches_arch_and_backend_and_max_verify_rows() {
        let mk = |name: &str, archs: &[&str], backends: &[&str], vs: bool, mvr: Option<u32>| {
            DiscoveredPlugin {
                name: name.into(),
                path: PathBuf::from(name),
                capabilities: Some(PluginCapabilities {
                    plugin: name.into(),
                    protocol: "acrd-0.6".into(),
                    backends: backends.iter().map(|s| (*s).into()).collect(),
                    roles: vec!["head".into(), "stage".into(), "tail".into()],
                    architectures: archs.iter().map(|s| (*s).into()).collect(),
                    drafters: vec!["none".into(), "dflash2".into()],
                    modalities: vec!["text".into()],
                    virtual_slice: vs,
                    head_output: false,
                    max_verify_rows: mvr,
                    multi_device_backends: vec![],
                    max_remote_experts: None,
                }),
                note: None,
            }
        };
        let plugins = vec![
            mk("accord-engine-alpha", &["qwen4exp"], &["cuda", "cpu"], true, Some(16)),
            mk("accord-engine-beta", &["gemma4", "qwen35moe"], &["cuda"], true, Some(16)),
            mk("accord-engine-gamma", &["qwen4exp"], &["cuda"], false, Some(4)),
        ];
        assert!(matches!(
            select_compatible_plugin(&plugins, "gemma4", Some("cuda")),
            AutoPluginSelection::Single(p) if p.name == "accord-engine-beta"
        ));
        assert_eq!(
            select_compatible_plugin(&plugins, "gemma4", Some("cpu")),
            AutoPluginSelection::None
        );
        assert!(matches!(
            select_compatible_plugin(&plugins, "qwen4exp", Some("cpu")),
            AutoPluginSelection::Single(p) if p.name == "accord-engine-alpha"
        ));
        match select_compatible_plugin(&plugins, "qwen4exp", None) {
            AutoPluginSelection::Single(p) => {
                assert_eq!(p.name, "accord-engine-alpha");
                assert_eq!(p.capabilities.as_ref().unwrap().max_verify_rows, Some(16));
            }
            other => panic!("expected Single(alpha) over legacy gamma, got {other:?}"),
        }

        // Multiple virtual_slice plugins supporting the same arch+backend must NOT tie-break by name.
        let competing = vec![
            mk("accord-engine-llamacpp", &["qwen4exp", "gemma4"], &["cuda", "cpu"], true, Some(16)),
            mk("accord-engine-strata", &["qwen4exp"], &["cuda"], true, Some(8)),
            mk("accord-engine-beta", &["gemma4"], &["cuda"], true, Some(8)),
        ];
        match select_compatible_plugin(&competing, "qwen4exp", Some("cuda")) {
            AutoPluginSelection::Ambiguous(cands) => {
                let names: Vec<&str> = cands.iter().map(|p| p.name.as_str()).collect();
                assert_eq!(names, vec!["accord-engine-llamacpp", "accord-engine-strata"]);
            }
            other => panic!("expected Ambiguous for qwen4exp+cuda, got {other:?}"),
        }
        // Backend filter narrowing to a single plugin succeeds cleanly.
        assert!(matches!(
            select_compatible_plugin(&competing, "qwen4exp", Some("cpu")),
            AutoPluginSelection::Single(p) if p.name == "accord-engine-llamacpp"
        ));
    }

    #[test]
    fn multi_device_backends_matches_case_insensitively_and_rejects_auto() {
        let caps = PluginCapabilities {
            plugin: "accord-engine-strata".into(),
            backends: vec!["cuda".into(), "cpu".into()],
            multi_device_backends: vec!["cuda".into()],
            ..Default::default()
        };
        assert!(plugin_supports_multi_device_backend(&caps, "cuda"));
        assert!(plugin_supports_multi_device_backend(&caps, "CUDA"));
        assert!(!plugin_supports_multi_device_backend(&caps, "vulkan"));
        assert!(!plugin_supports_multi_device_backend(&caps, "auto"));
        assert!(!plugin_supports_multi_device_backend(&caps, ""));
    }

    #[test]
    fn expert_role_filtering_ignores_architectures_and_fails_closed_on_ambiguity() {
        let mk = |name: &str, roles: &[&str], backends: &[&str], archs: &[&str]| DiscoveredPlugin {
            name: name.into(),
            path: PathBuf::from(name),
            capabilities: Some(PluginCapabilities {
                plugin: name.into(),
                protocol: "acrd-0.6".into(),
                backends: backends.iter().map(|s| (*s).into()).collect(),
                roles: roles.iter().map(|s| (*s).into()).collect(),
                architectures: archs.iter().map(|s| (*s).into()).collect(),
                ..Default::default()
            }),
            note: None,
        };

        let stage_only = mk("accord-engine-stage", &["head", "stage", "tail"], &["cpu", "cuda"], &["qwen3moe"]);
        let ep_cpu = mk("accord-engine-ep-a", &["head", "stage", "tail", "Expert"], &["cpu", "vulkan"], &[]);
        let ep_cuda = mk("accord-engine-ep-b", &["expert"], &["cuda", "cpu"], &["gemma4"]);
        let legacy = DiscoveredPlugin {
            name: "accord-engine-legacy".into(),
            path: PathBuf::from("accord-engine-legacy"),
            capabilities: None,
            note: Some("legacy".into()),
        };

        assert!(!plugin_supports_role(stage_only.capabilities.as_ref().unwrap(), "expert"));
        assert!(plugin_supports_role(ep_cpu.capabilities.as_ref().unwrap(), "expert"));
        assert!(plugin_supports_role(ep_cpu.capabilities.as_ref().unwrap(), "EXPERT"));
        assert!(!plugin_supports_role(ep_cpu.capabilities.as_ref().unwrap(), ""));

        let plugins = vec![stage_only.clone(), ep_cpu, ep_cuda, legacy];
        // Both ep-a and ep-b support cpu -> fail-closed Ambiguous (sorted deterministically).
        match select_compatible_expert_plugin(&plugins, Some("cpu")) {
            AutoPluginSelection::Ambiguous(cands) => {
                let names: Vec<&str> = cands.iter().map(|p| p.name.as_str()).collect();
                assert_eq!(names, vec!["accord-engine-ep-a", "accord-engine-ep-b"]);
            }
            other => panic!("expected Ambiguous for cpu expert, got {other:?}"),
        }
        // Narrowing by vulkan selects ep-a (even though architectures is empty!).
        assert!(matches!(
            select_compatible_expert_plugin(&plugins, Some("vulkan")),
            AutoPluginSelection::Single(p) if p.name == "accord-engine-ep-a"
        ));
        // Narrowing by cuda selects ep-b.
        assert!(matches!(
            select_compatible_expert_plugin(&plugins, Some("cuda")),
            AutoPluginSelection::Single(p) if p.name == "accord-engine-ep-b"
        ));
        // Unsupported backend or stage-only list returns None.
        assert_eq!(
            select_compatible_expert_plugin(&plugins, Some("metal")),
            AutoPluginSelection::None
        );
        assert_eq!(
            select_compatible_expert_plugin(&[stage_only], Some("cpu")),
            AutoPluginSelection::None
        );
    }

    #[test]
    fn head_output_capability_defaults_false_and_parses_true() {
        let without = r#"{"plugin":"accord-engine-old","protocol":"acrd-0.6"}"#;
        let caps_old: PluginCapabilities = serde_json::from_str(without).unwrap();
        assert!(!caps_old.head_output);

        let with_ho = r#"{"plugin":"accord-engine-new","protocol":"acrd-0.6","head_output":true}"#;
        let caps_new: PluginCapabilities = serde_json::from_str(with_ho).unwrap();
        assert!(caps_new.head_output);
    }

    #[test]
    fn capabilities_cache_hits_invalidates_on_size_or_mtime_and_skips_transient_errors() {
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(1);

        let dir = std::env::temp_dir().join(format!(
            "accord_caps_cache_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        let bin = dir.join("accord-engine-demo");
        fs::write(&bin, b"v1").unwrap();

        let cache = Mutex::new(CapsCache::new(2));
        let calls = AtomicUsize::new(0);
        let mk_ok = |tag: &str, name: &str, path: &Path| {
            (
                DiscoveredPlugin {
                    name: name.to_string(),
                    path: path.to_path_buf(),
                    capabilities: Some(PluginCapabilities {
                        plugin: tag.to_string(),
                        ..Default::default()
                    }),
                    note: None,
                },
                true,
            )
        };

        let first = probe_plugin_capabilities_with(&cache, "demo", &bin, |n, p| {
            calls.fetch_add(1, Ordering::SeqCst);
            mk_ok("v1", n, p)
        });
        assert_eq!(first.capabilities.as_ref().unwrap().plugin, "v1");
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Unchanged binary hits cache without re-running probe.
        let second = probe_plugin_capabilities_with(&cache, "demo-alias", &bin, |n, p| {
            calls.fetch_add(1, Ordering::SeqCst);
            mk_ok("unexpected", n, p)
        });
        assert_eq!(second.name, "demo-alias");
        assert_eq!(second.capabilities.as_ref().unwrap().plugin, "v1");
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Size change invalidates cache.
        fs::write(&bin, b"v2-longer").unwrap();
        let third = probe_plugin_capabilities_with(&cache, "demo", &bin, |n, p| {
            calls.fetch_add(1, Ordering::SeqCst);
            mk_ok("v2", n, p)
        });
        assert_eq!(third.capabilities.as_ref().unwrap().plugin, "v2");
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        // mtime change with identical length invalidates cache.
        let bumped = SystemTime::now() + Duration::from_secs(30);
        fs::OpenOptions::new()
            .write(true)
            .open(&bin)
            .unwrap()
            .set_modified(bumped)
            .unwrap();
        let fourth = probe_plugin_capabilities_with(&cache, "demo", &bin, |n, p| {
            calls.fetch_add(1, Ordering::SeqCst);
            mk_ok("v3", n, p)
        });
        assert_eq!(fourth.capabilities.as_ref().unwrap().plugin, "v3");
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        // Transient failure is NOT cached; deterministic legacy result IS cached.
        let flaky = dir.join("accord-engine-flaky");
        fs::write(&flaky, b"f").unwrap();
        for _ in 0..2 {
            let r = probe_plugin_capabilities_with(&cache, "flaky", &flaky, |n, p| {
                calls.fetch_add(1, Ordering::SeqCst);
                (
                    DiscoveredPlugin {
                        name: n.to_string(),
                        path: p.to_path_buf(),
                        capabilities: None,
                        note: Some("capabilities probe timed out".into()),
                    },
                    false,
                )
            });
            assert!(r.capabilities.is_none());
        }
        assert_eq!(calls.load(Ordering::SeqCst), 5);

        for _ in 0..2 {
            let r = probe_plugin_capabilities_with(&cache, "flaky", &flaky, |n, p| {
                calls.fetch_add(1, Ordering::SeqCst);
                (
                    DiscoveredPlugin {
                        name: n.to_string(),
                        path: p.to_path_buf(),
                        capabilities: None,
                        note: Some("legacy plugin (no --accord-capabilities)".into()),
                    },
                    true,
                )
            });
            assert!(r.capabilities.is_none());
        }
        assert_eq!(calls.load(Ordering::SeqCst), 6);

        // Bounded eviction (max_entries = 2): inserting a 3rd entry evicts the least-recently used (`bin`).
        let third_bin = dir.join("accord-engine-extra");
        fs::write(&third_bin, b"e").unwrap();
        let _ = probe_plugin_capabilities_with(&cache, "extra", &third_bin, |n, p| {
            calls.fetch_add(1, Ordering::SeqCst);
            mk_ok("extra", n, p)
        });
        assert_eq!(cache.lock().unwrap().entries.len(), 2);
        let _ = probe_plugin_capabilities_with(&cache, "demo", &bin, |n, p| {
            calls.fetch_add(1, Ordering::SeqCst);
            mk_ok("v3-reprobed", n, p)
        });
        assert_eq!(calls.load(Ordering::SeqCst), 8);

        let _ = fs::remove_dir_all(&dir);
    }
}
