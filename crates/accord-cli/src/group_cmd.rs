//! Named cluster lineup management (`accord group ls|set|use|rm`) over Host `cluster.toml`.
//!
//! Role: lets a Host define reusable `[groups.<name>]` island lineups and choose the default
//! `[cluster].active_group` without altering 1:1 `HostKeystore` pairing credentials.
//! Inputs: `GroupLsArgs`, `GroupSetArgs`, `GroupUseArgs`, `GroupRmArgs`, `cluster.toml`, and
//! optional `HostKeystore` (`#slot` labels).
//! Outputs: validated, comment-preserving atomic `.toml` updates and human or JSON summaries.
//! Invariants: `"all"` is reserved; every mutation validates the full TOML document with
//! `ClusterConfig::parse_accord_toml` + `.validate()` before atomic temp-file + rename write.

use crate::keystore::{HostKeystore, PairedIslandEntry, accord_data_dir, is_safe_ident};
use accord_config::{ClusterConfig, NormalizedCluster};
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct GroupLsArgs { pub config: Option<PathBuf>, pub json: bool }
#[derive(Clone, Debug)]
pub struct GroupSetArgs { pub name: String, pub islands: Vec<String>, pub config: Option<PathBuf>, pub json: bool }
#[derive(Clone, Debug)]
pub struct GroupUseArgs { pub name: String, pub config: Option<PathBuf>, pub json: bool }
#[derive(Clone, Debug)]
pub struct GroupRmArgs { pub name: String, pub config: Option<PathBuf>, pub json: bool }

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct GroupMemberView { island_id: String, slot_num: Option<u32> }

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct GroupRowView {
    name: String,
    active: bool,
    #[serde(rename = "use")]
    use_group: bool,
    tier: Option<u32>,
    islands: Vec<GroupMemberView>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct GroupLsReport {
    config: String,
    host_island: String,
    active_group: Option<String>,
    effective_group: String,
    groups: Vec<GroupRowView>,
}

/// Resolve cluster config path: explicit `-c`, `<ACCORD_HOME>/cluster.toml`,
/// legacy `<ACCORD_HOME>/groups/default.toml`, or `./cluster.toml`.
pub fn resolve_group_config_path(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        ensure!(p.is_file(), "cluster config not found: {}", p.display());
        return Ok(p.to_path_buf());
    }
    if let Ok(home) = accord_data_dir() {
        for cand in [home.join("cluster.toml"), home.join("groups").join("default.toml")] {
            if cand.is_file() { return Ok(cand); }
        }
    }
    let cwd = PathBuf::from("cluster.toml");
    if cwd.is_file() { return Ok(cwd); }
    bail!(
        "no cluster.toml found (checked <ACCORD_HOME>/cluster.toml, <ACCORD_HOME>/groups/default.toml, ./cluster.toml); \
         run 'accord setup' or 'accord link open', or pass '-c <path>'"
    );
}

fn load_writable_cluster_toml(explicit: Option<&Path>) -> Result<(PathBuf, String, NormalizedCluster)> {
    let path = resolve_group_config_path(explicit)?;
    if path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("json")) {
        bail!("`accord group` edits `.toml` cluster configs only (got {})", path.display());
    }
    let existing = fs::read_to_string(&path).with_context(|| format!("failed to read {}", path.display()))?;
    let norm = ClusterConfig::parse_accord_toml(&existing)?.validate()?;
    Ok((path, existing, norm))
}

fn load_optional_keystore_entries(host_island: &str) -> BTreeMap<String, PairedIslandEntry> {
    let Ok(path) = HostKeystore::file_path() else { return BTreeMap::new() };
    if !path.is_file() { return BTreeMap::new(); }
    HostKeystore::load_or_init(host_island).map(|ks| ks.islands).unwrap_or_default()
}

fn format_available_islands(norm: &NormalizedCluster, ks: &BTreeMap<String, PairedIslandEntry>) -> String {
    let items: Vec<String> = norm
        .islands
        .keys()
        .map(|id| match ks.get(id).and_then(|e| e.slot_num) {
            Some(slot) => format!("{id} (#{slot})"),
            None if id == &norm.host_island => format!("{id} (host)"),
            None => id.clone(),
        })
        .collect();
    if items.is_empty() { "(none)".to_string() } else { items.join(", ") }
}

fn format_defined_groups(norm: &NormalizedCluster) -> String {
    if norm.groups.is_empty() { "(none)".to_string() } else { norm.groups.keys().map(String::as_str).collect::<Vec<_>>().join(", ") }
}

fn parse_group_island_tokens(
    raw_args: &[String],
    norm: &NormalizedCluster,
    ks: &BTreeMap<String, PairedIslandEntry>,
) -> Result<Vec<String>> {
    let tokens: Vec<&str> = raw_args
        .iter()
        .flat_map(|raw| raw.split(|c: char| c == ',' || c.is_whitespace()))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    ensure!(!tokens.is_empty(), "specify at least one island ID, '#<slot>', or 'local' for a Host-only group");
    if tokens.iter().any(|t| t.eq_ignore_ascii_case("local")) {
        ensure!(tokens.len() == 1, "'local' selects a Host-only group and cannot be combined with other islands");
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for tok in tokens {
        let resolved = if let Some(slot_raw) = tok.strip_prefix('#') {
            let slot: u32 = slot_raw
                .parse()
                .with_context(|| format!("invalid slot selector {tok:?} (expected '#<number>')"))?;
            let Some((id, _)) = ks.iter().find(|(_, e)| e.slot_num == Some(slot)) else {
                bail!("unknown slot '#{slot}' (available islands: {})", format_available_islands(norm, ks));
            };
            ensure!(
                norm.islands.contains_key(id),
                "paired slot '#{slot}' ({id}) is not defined in cluster.toml (available: {})",
                format_available_islands(norm, ks)
            );
            id.clone()
        } else {
            ensure!(
                norm.islands.contains_key(tok),
                "unknown island '{tok}' (available islands: {})",
                format_available_islands(norm, ks)
            );
            tok.to_string()
        };
        if seen.insert(resolved.clone()) { out.push(resolved); }
    }
    Ok(out)
}

fn build_group_ls_report(
    config_path: &Path,
    norm: &NormalizedCluster,
    ks: &BTreeMap<String, PairedIslandEntry>,
) -> GroupLsReport {
    let active_group = norm.active_group.clone();
    let effective_group = active_group.clone().unwrap_or_else(|| "all".to_string());
    let groups = norm
        .groups
        .iter()
        .map(|(name, gcfg)| GroupRowView {
            name: name.clone(),
            active: active_group.as_deref() == Some(name.as_str()),
            use_group: gcfg.use_group,
            tier: gcfg.tier,
            islands: gcfg
                .islands
                .iter()
                .map(|id| GroupMemberView { island_id: id.clone(), slot_num: ks.get(id).and_then(|e| e.slot_num) })
                .collect(),
        })
        .collect();
    GroupLsReport { config: config_path.display().to_string(), host_island: norm.host_island.clone(), active_group, effective_group, groups }
}

fn render_group_ls_human(report: &GroupLsReport) -> String {
    let mut out = format!("Cluster groups ({}):\n", report.config);
    let all_mark = if report.active_group.is_none() { "*" } else { " " };
    out.push_str(&format!("{all_mark} {:<18} [all enabled islands]\n", "all (default)"));
    for row in &report.groups {
        let mark = if row.active { "*" } else { " " };
        let members = if row.islands.is_empty() {
            "(Host-only)".to_string()
        } else {
            row.islands
                .iter()
                .map(|m| m.slot_num.map_or_else(|| m.island_id.clone(), |s| format!("#{s} {}", m.island_id)))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let suffix = if !row.use_group { " [use=false]" } else { "" };
        out.push_str(&format!("{mark} {:<18} {members}{suffix}\n", row.name));
    }
    if report.groups.is_empty() {
        out.push_str("  (no named groups yet — run `accord group set <name> <islands...>`)\n");
    }
    out
}

/// `accord group ls`: list `[groups.<name>]`, marking the active group (`*`) or `all (default)`.
pub fn run_group_ls(args: GroupLsArgs) -> Result<()> {
    let path = resolve_group_config_path(args.config.as_deref())?;
    let norm = ClusterConfig::load_path(&path)?.validate()?;
    let ks = load_optional_keystore_entries(&norm.host_island);
    let report = build_group_ls_report(&path, &norm, &ks);
    if args.json { println!("{}", serde_json::to_string_pretty(&report)?); } else { print!("{}", render_group_ls_human(&report)); }
    Ok(())
}

/// `accord group set <name> <islands...>`: create or update `[groups.<name>]` in cluster `.toml`.
pub fn run_group_set(args: GroupSetArgs) -> Result<()> {
    let name = args.name.trim();
    ensure!(!name.eq_ignore_ascii_case("all"), "group name \"all\" is reserved; pick a different name");
    ensure!(is_safe_ident(name), "invalid group name {name:?} (allowed: ASCII letters, digits, '_', '-')");
    let (path, existing, norm) = load_writable_cluster_toml(args.config.as_deref())?;
    let ks = load_optional_keystore_entries(&norm.host_island);
    let resolved = parse_group_island_tokens(&args.islands, &norm, &ks)?;
    write_validated_cluster_toml(&path, &upsert_group_section_in_toml(&existing, name, &resolved))?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({
            "action": "set", "config": path.display().to_string(),
            "group": name, "islands": resolved, "host_only": resolved.is_empty(),
        }))?);
    } else if resolved.is_empty() {
        println!("Saved group '{name}' (Host-only) in {}.", path.display());
    } else {
        println!("Saved group '{name}' = [{}] in {}.", resolved.join(", "), path.display());
    }
    Ok(())
}

/// `accord group use <name|all>`: set `[cluster].active_group` or reset to `"all"`.
pub fn run_group_use(args: GroupUseArgs) -> Result<()> {
    let name = args.name.trim();
    ensure!(!name.is_empty(), "group name must not be empty");
    let (path, existing, norm) = load_writable_cluster_toml(args.config.as_deref())?;
    let target = if name.eq_ignore_ascii_case("all") {
        None
    } else {
        ensure!(is_safe_ident(name), "invalid group name {name:?} (allowed: ASCII letters, digits, '_', '-')");
        ensure!(
            norm.groups.contains_key(name),
            "group '{name}' is not defined in {} (defined: {})\n\
             Hint: create it first with `accord group set {name} <islands...>`.",
            path.display(), format_defined_groups(&norm)
        );
        Some(name)
    };
    write_validated_cluster_toml(&path, &set_active_group_in_toml(&existing, target)?)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({
            "action": "use", "config": path.display().to_string(),
            "active_group": target, "effective_group": target.unwrap_or("all"),
        }))?);
    } else if let Some(g) = target {
        println!("Active group set to '{g}' in {}.", path.display());
    } else {
        println!("Active group reset to all (default) in {}.", path.display());
    }
    Ok(())
}

/// `accord group rm <name>`: remove `[groups.<name>]` and clear `active_group` if it matched.
pub fn run_group_rm(args: GroupRmArgs) -> Result<()> {
    let name = args.name.trim();
    ensure!(!name.eq_ignore_ascii_case("all"), "cannot remove built-in group \"all\"");
    ensure!(is_safe_ident(name), "invalid group name {name:?} (allowed: ASCII letters, digits, '_', '-')");
    let (path, existing, norm) = load_writable_cluster_toml(args.config.as_deref())?;
    ensure!(
        norm.groups.contains_key(name),
        "group '{name}' is not defined in {} (defined: {})",
        path.display(), format_defined_groups(&norm)
    );
    let cleared_active = norm.active_group.as_deref() == Some(name);
    let mut updated = remove_group_section_from_toml(&existing, name);
    if cleared_active { updated = set_active_group_in_toml(&updated, None)?; }
    write_validated_cluster_toml(&path, &updated)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({
            "action": "rm", "config": path.display().to_string(),
            "removed_group": name, "cleared_active_group": cleared_active,
        }))?);
    } else if cleared_active {
        println!("Removed group '{name}' and reset active group to all (default) in {}.", path.display());
    } else {
        println!("Removed group '{name}' from {}.", path.display());
    }
    Ok(())
}

fn write_validated_cluster_toml(path: &Path, content: &str) -> Result<()> {
    let _ = ClusterConfig::parse_accord_toml(content)
        .and_then(|c| c.validate())
        .with_context(|| format!("refusing to write {}: updated cluster config failed validation", path.display()))?;
    crate::fs_atomic::write_text_atomic(path, content)
}

fn scan_toml_code(line: &str) -> (&str, i32) {
    let bytes = line.as_bytes();
    let (mut i, mut in_d, mut in_s, mut delta) = (0usize, false, false, 0i32);
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if in_d => { i += 2; continue; }
            b'"' if !in_s => in_d = !in_d,
            b'\'' if !in_d => in_s = !in_s,
            b'#' if !in_d && !in_s => return (&line[..i], delta),
            b'[' | b'{' if !in_d && !in_s => delta += 1,
            b']' | b'}' if !in_d && !in_s => delta -= 1,
            _ => {}
        }
        i += 1;
    }
    (line, delta)
}

fn parse_table_header(line: &str) -> Option<Vec<String>> {
    let clean = scan_toml_code(line.strip_prefix('\u{feff}').unwrap_or(line)).0.trim();
    if !clean.starts_with('[') || clean.starts_with("[[") || !clean.ends_with(']') { return None; }
    let inner = clean[1..clean.len() - 1].trim();
    if inner.is_empty() { return None; }
    Some(inner.split('.').map(|s| s.trim().trim_matches('"').trim_matches('\'').to_string()).collect())
}

fn line_key_matches(line: &str, target_key: &str) -> bool {
    let clean = scan_toml_code(line).0.trim();
    !clean.is_empty()
        && !clean.starts_with('[')
        && clean.split_once('=').is_some_and(|(lhs, _)| lhs.trim().trim_matches('"').trim_matches('\'') == target_key)
}

fn find_section_span(lines: &[String], expected: &[&str]) -> Option<(usize, usize)> {
    let mut start = None;
    for (idx, line) in lines.iter().enumerate() {
        if let Some(segs) = parse_table_header(line) {
            if let Some(s) = start { return Some((s, idx)); }
            if segs.len() == expected.len() && segs.iter().zip(expected).all(|(a, b)| a == b) {
                start = Some(idx);
            }
        }
    }
    start.map(|s| (s, lines.len()))
}

fn join_lines_clean(lines: &[String]) -> String {
    let (mut out, mut prev_blank) = (String::new(), false);
    for line in lines {
        let is_blank = line.trim().is_empty();
        if is_blank && prev_blank { continue; }
        out.push_str(line);
        out.push('\n');
        prev_blank = is_blank;
    }
    while out.ends_with("\n\n") { out.pop(); }
    out
}

fn upsert_group_section_in_toml(src: &str, group_name: &str, islands: &[String]) -> String {
    let mut lines: Vec<String> = src.lines().map(str::to_string).collect();
    let assign = format!("islands = [{}]", islands.iter().map(|id| format!("{id:?}")).collect::<Vec<_>>().join(", "));
    if let Some((sec_start, sec_end)) = find_section_span(&lines, &["groups", group_name]) {
        for i in (sec_start + 1)..sec_end {
            if line_key_matches(&lines[i], "islands") {
                let (mut depth, mut end) = (scan_toml_code(&lines[i]).1, i + 1);
                while depth > 0 && end < sec_end {
                    depth += scan_toml_code(&lines[end]).1;
                    end += 1;
                }
                lines.splice(i..end, std::iter::once(assign));
                return join_lines_clean(&lines);
            }
        }
        lines.insert(sec_start + 1, assign);
        return join_lines_clean(&lines);
    }
    if !lines.is_empty() && !lines.last().is_some_and(|l| l.trim().is_empty()) { lines.push(String::new()); }
    lines.push(format!("[groups.{group_name}]"));
    lines.push(assign);
    join_lines_clean(&lines)
}

fn remove_group_section_from_toml(src: &str, group_name: &str) -> String {
    let mut lines: Vec<String> = src.lines().map(str::to_string).collect();
    if let Some((sec_start, sec_end)) = find_section_span(&lines, &["groups", group_name]) {
        lines.drain(sec_start..sec_end);
    }
    join_lines_clean(&lines)
}

fn set_active_group_in_toml(src: &str, active: Option<&str>) -> Result<String> {
    let mut lines: Vec<String> = src.lines().map(str::to_string).collect();
    let Some((sec_start, sec_end)) = find_section_span(&lines, &["cluster"]) else {
        bail!("cluster config is missing a [cluster] section");
    };
    let existing_idx = ((sec_start + 1)..sec_end).find(|&idx| line_key_matches(&lines[idx], "active_group"));
    match (active, existing_idx) {
        (Some(name), Some(idx)) => lines[idx] = format!("active_group = {name:?}"),
        (Some(name), None) => {
            let mut insert_at = sec_end;
            while insert_at > sec_start + 1 && lines[insert_at - 1].trim().is_empty() { insert_at -= 1; }
            lines.insert(insert_at, format!("active_group = {name:?}"));
        }
        (None, Some(idx)) => { lines.remove(idx); }
        (None, None) => {}
    }
    Ok(join_lines_clean(&lines))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ux_e2e_tests::ACCORD_HOME_LOCK;
    use std::ffi::OsString;
    use std::net::SocketAddr;
    use std::sync::MutexGuard;
    use std::sync::atomic::{AtomicU64, Ordering};

    static GROUP_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    struct HomeGuard {
        _lock: MutexGuard<'static, ()>,
        prev: Option<OsString>,
        dir: PathBuf,
    }

    impl HomeGuard {
        fn new(tag: &str) -> Self {
            let lock = ACCORD_HOME_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let prev = std::env::var_os("ACCORD_HOME");
            let seq = GROUP_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "accord_group_cmd_{tag}_{}_{}",
                std::process::id(),
                seq
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            // SAFETY: serialized across the test binary by ACCORD_HOME_LOCK.
            unsafe { std::env::set_var("ACCORD_HOME", &dir) };
            Self { _lock: lock, prev, dir }
        }
    }

    impl Drop for HomeGuard {
        fn drop(&mut self) {
            // SAFETY: serialized across the test binary by ACCORD_HOME_LOCK.
            match self.prev.as_ref() {
                Some(v) => unsafe { std::env::set_var("ACCORD_HOME", v) },
                None => unsafe { std::env::remove_var("ACCORD_HOME") },
            }
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    fn sample_cluster_toml() -> &'static str {
        r#"# Main cluster comment
[cluster]
host = "host_pc"
leader = "host_pc.gpu1"
default_model = "qwen38"

[models.qwen38]
path = "/models/qwen38.gguf"

# Host island
[islands.host_pc]
address = "192.0.2.10:30550"
[islands.host_pc.units]
gpu1_vram = { use = true, budget = "12GiB" }

# Worker A
[islands.worker_a]
address = "192.0.2.11:30550"
tier = 2
[islands.worker_a.units]
sys_ram = { use = true, budget = "16GiB", by = "cpu" }

# Worker B
[islands.worker_b]
address = "192.0.2.12:30550"
tier = 2
[islands.worker_b.units]
sys_ram = { use = true, budget = "16GiB", by = "cpu" }

[groups.existing]
# keep this comment and tier
islands = [
    "worker_a",
]
tier = 2
"#
    }

    fn sample_keystore(home: &Path) -> HostKeystore {
        let mut ks = HostKeystore::new("host_pc");
        let addr_a: SocketAddr = "192.0.2.11:30550".parse().unwrap();
        let addr_b: SocketAddr = "192.0.2.12:30550".parse().unwrap();
        ks.upsert_island(PairedIslandEntry {
            island_id: "worker_a".into(),
            address: addr_a,
            secret_hex: "11".repeat(32),
            cache_dir: home.join("cache_a").display().to_string(),
            slot_num: Some(1),
            hostname: Some("mini-a".into()),
        });
        ks.upsert_island(PairedIslandEntry {
            island_id: "worker_b".into(),
            address: addr_b,
            secret_hex: "22".repeat(32),
            cache_dir: home.join("cache_b").display().to_string(),
            slot_num: Some(2),
            hostname: Some("mini-b".into()),
        });
        ks
    }

    #[test]
    fn toml_helpers_preserve_comments_models_islands_and_multiline_groups() {
        let src = sample_cluster_toml();
        let updated = upsert_group_section_in_toml(src, "existing", &["worker_b".into()]);
        assert!(updated.contains("# Main cluster comment"));
        assert!(updated.contains("# keep this comment and tier"));
        assert!(updated.contains("tier = 2"));
        assert!(updated.contains("[models.qwen38]"));
        assert!(updated.contains("[islands.worker_a]"));
        assert!(updated.contains("islands = [\"worker_b\"]"));
        let norm = ClusterConfig::parse_accord_toml(&updated).unwrap().validate().unwrap();
        assert_eq!(norm.groups["existing"].islands, vec!["worker_b"]);
        assert_eq!(norm.groups["existing"].tier, Some(2));

        let with_solo = upsert_group_section_in_toml(&updated, "solo", &[]);
        let with_active = set_active_group_in_toml(&with_solo, Some("solo")).unwrap();
        let norm2 = ClusterConfig::parse_accord_toml(&with_active).unwrap().validate().unwrap();
        assert_eq!(norm2.active_group.as_deref(), Some("solo"));
        assert!(norm2.groups["solo"].islands.is_empty());

        let reset = set_active_group_in_toml(&with_active, None).unwrap();
        let removed = remove_group_section_from_toml(&reset, "solo");
        assert!(!removed.contains("active_group"));
        assert!(!removed.contains("[groups.solo]"));
        assert!(removed.contains("# Main cluster comment"));
        assert!(removed.contains("[groups.existing]"));
        let norm3 = ClusterConfig::parse_accord_toml(&removed).unwrap().validate().unwrap();
        assert_eq!(norm3.active_group, None);
        assert!(!norm3.groups.contains_key("solo"));
    }

    #[test]
    fn group_set_use_ls_rm_end_to_end_with_slot_resolution_and_json() {
        let guard = HomeGuard::new("e2e");
        let cfg_path = guard.dir.join("cluster.toml");
        fs::write(&cfg_path, sample_cluster_toml()).unwrap();
        sample_keystore(&guard.dir).save().unwrap();

        run_group_set(GroupSetArgs {
            name: "duo".into(),
            islands: vec!["#1, worker_b".into(), "worker_a".into()],
            config: None,
            json: false,
        })
        .unwrap();
        run_group_set(GroupSetArgs {
            name: "solo".into(),
            islands: vec!["local".into()],
            config: None,
            json: true,
        })
        .unwrap();
        run_group_use(GroupUseArgs { name: "duo".into(), config: None, json: false }).unwrap();

        let norm = ClusterConfig::load_path(&cfg_path).unwrap().validate().unwrap();
        assert_eq!(norm.active_group.as_deref(), Some("duo"));
        assert_eq!(norm.groups["duo"].islands, vec!["worker_a", "worker_b"]);
        assert!(norm.groups["solo"].islands.is_empty());

        let ks_entries = load_optional_keystore_entries(&norm.host_island);
        let report = build_group_ls_report(&cfg_path, &norm, &ks_entries);
        let human = render_group_ls_human(&report);
        assert!(human.contains("  all (default)"), "human=\n{human}");
        assert!(human.contains("* duo"), "human=\n{human}");
        assert!(human.contains("#1 worker_a, #2 worker_b"), "human=\n{human}");
        assert!(human.contains("solo") && human.contains("(Host-only)"), "human=\n{human}");
        let json_val: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&report).unwrap()).unwrap();
        assert_eq!(json_val["active_group"], "duo");
        assert_eq!(json_val["effective_group"], "duo");

        run_group_rm(GroupRmArgs { name: "duo".into(), config: None, json: true }).unwrap();
        let after_rm = ClusterConfig::load_path(&cfg_path).unwrap().validate().unwrap();
        assert_eq!(after_rm.active_group, None);
        assert!(!after_rm.groups.contains_key("duo"));
        let human_after = render_group_ls_human(&build_group_ls_report(&cfg_path, &after_rm, &ks_entries));
        assert!(human_after.contains("* all (default)"), "human=\n{human_after}");

        run_group_use(GroupUseArgs { name: "solo".into(), config: None, json: true }).unwrap();
        assert_eq!(
            ClusterConfig::load_path(&cfg_path).unwrap().validate().unwrap().active_group.as_deref(),
            Some("solo")
        );
        run_group_use(GroupUseArgs { name: "ALL".into(), config: None, json: false }).unwrap();
        assert_eq!(ClusterConfig::load_path(&cfg_path).unwrap().validate().unwrap().active_group, None);

        run_group_ls(GroupLsArgs { config: Some(cfg_path.clone()), json: false }).unwrap();
        run_group_ls(GroupLsArgs { config: Some(cfg_path), json: true }).unwrap();
    }

    #[test]
    fn group_commands_reject_invalid_names_reserved_all_and_unknown_targets() {
        let guard = HomeGuard::new("invalid");
        let cfg_path = guard.dir.join("cluster.toml");
        fs::write(&cfg_path, sample_cluster_toml()).unwrap();

        assert!(run_group_set(GroupSetArgs {
            name: "all".into(), islands: vec!["worker_a".into()],
            config: Some(cfg_path.clone()), json: false,
        }).is_err());
        assert!(run_group_rm(GroupRmArgs {
            name: "ALL".into(), config: Some(cfg_path.clone()), json: false,
        }).is_err());
        assert!(run_group_set(GroupSetArgs {
            name: "bad name!".into(), islands: vec!["worker_a".into()],
            config: Some(cfg_path.clone()), json: false,
        }).is_err());

        let err_unk = run_group_set(GroupSetArgs {
            name: "team".into(), islands: vec!["ghost_box".into()],
            config: Some(cfg_path.clone()), json: false,
        })
        .unwrap_err()
        .to_string();
        assert!(err_unk.contains("ghost_box") && err_unk.contains("worker_a"), "err={err_unk}");

        assert!(run_group_set(GroupSetArgs {
            name: "mix".into(), islands: vec!["local".into(), "worker_a".into()],
            config: Some(cfg_path.clone()), json: false,
        }).is_err());
        assert!(run_group_use(GroupUseArgs {
            name: "missing".into(), config: Some(cfg_path.clone()), json: false,
        }).is_err());
        assert!(run_group_rm(GroupRmArgs {
            name: "missing".into(), config: Some(cfg_path.clone()), json: false,
        }).is_err());

        let json_path = guard.dir.join("cluster.json");
        fs::write(&json_path, "{}").unwrap();
        assert!(run_group_use(GroupUseArgs {
            name: "all".into(), config: Some(json_path), json: false,
        }).is_err());

        // Legacy <ACCORD_HOME>/groups/default.toml fallback when cluster.toml is absent.
        let _ = fs::remove_file(&cfg_path);
        let legacy_dir = guard.dir.join("groups");
        fs::create_dir_all(&legacy_dir).unwrap();
        let legacy_path = legacy_dir.join("default.toml");
        fs::write(&legacy_path, sample_cluster_toml()).unwrap();
        assert_eq!(resolve_group_config_path(None).unwrap(), legacy_path);
    }
}
