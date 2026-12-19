//! Link inventory and local teardown commands (`accord link out`, `accord link rm`, `accord link ls`)
//! plus atomic validated cluster TOML section rewrite helpers.
//!
//! Input: `LinkOutArgs` (Worker self-leave), `LinkRmArgs` (Host local roster removal),
//! and `LinkLsArgs` (Host paired islands + Worker linked hosts inventory).
//! Output: local `AgentState` / `HostKeystore` updates, validated atomic `.toml` rewrites
//! (stripping `[islands.<id>]` subtables and `[groups.*].islands` entries), `.part.*` temp cleanup,
//! and human or JSON summaries.
//! Invariants: `link out` never modifies `HostKeystore` or sends remote RPC; `link rm` never
//! removes `host_island` or sends remote RPC; TOML rewrites validate via `ClusterConfig` before
//! atomic rename; `.part.*` cleanup never follows symlinks or deletes `.gguf` slices.

mod toml_edit;

pub use toml_edit::{strip_island_from_group_arrays, strip_island_sections};
#[allow(unused_imports)]
pub(crate) use toml_edit::{
    parse_toml_table_header_segments, replace_island_base_sections, write_text_atomic,
};

use crate::keystore::{AgentState, HostKeystore, is_safe_ident};
use crate::local_cfg::{
    default_cluster_config_path, load_optional_cluster_config, resolve_cluster_config_path,
};
use crate::status_cmd::is_placeholder_hostname;
use crate::term_style::{Style, pad_right_visible};
use accord_config::ClusterConfig;
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct LinkOutArgs {
    pub island: Option<String>,
    pub group: Option<String>,
    pub all: bool,
    pub timeout_ms: u64,
    pub json: bool,
}

#[derive(Clone, Debug)]
pub struct LinkRmArgs {
    pub island: Option<String>,
    pub config: Option<PathBuf>,
    pub all: bool,
    pub json: bool,
}

#[derive(Clone, Debug)]
pub struct LinkLsArgs {
    pub group: Option<String>,
    pub config: Option<PathBuf>,
    pub json: bool,
}

#[derive(Clone, Debug, Serialize)]
struct LeftWorkerHost {
    host_id: String,
    island_id: String,
    cleaned_part_files: usize,
}

#[derive(Clone, Debug, Serialize)]
struct LinkOutReport {
    worker_left: Vec<LeftWorkerHost>,
    worker_state_deleted: bool,
    local_agent_stopped: bool,
}

#[derive(Clone, Debug, Serialize)]
struct RemovedHostPeer {
    island_id: String,
    slot_num: Option<u32>,
    address: Option<String>,
    removed_from_toml: bool,
    removed_from_keystore: bool,
}

#[derive(Clone, Debug, Serialize)]
struct LinkRmReport {
    removed: Vec<RemovedHostPeer>,
}

#[derive(Clone, Debug, Serialize)]
struct HostLinkRow {
    slot_num: Option<u32>,
    island_id: String,
    hostname: Option<String>,
    address: String,
    in_config: bool,
    groups: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
struct WorkerLinkRow {
    host_id: String,
    island_id: String,
    cache_dir: String,
    is_last_host: bool,
}

#[derive(Clone, Debug, Serialize)]
struct LinkLsReport {
    host_id: Option<String>,
    host_links: Vec<HostLinkRow>,
    worker_links: Vec<WorkerLinkRow>,
}

/// Remove regular `.part.*` temporary upload files inside `cache_dir` only.
/// Never follows symlinks and never touches `.gguf` slices or directories.
pub fn clean_part_temp_files(cache_dir: &Path) -> usize {
    let Ok(rd) = fs::read_dir(cache_dir) else {
        return 0;
    };
    let mut removed = 0usize;
    for entry in rd.flatten() {
        let path = entry.path();
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !fname.starts_with(".part.") {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !meta.file_type().is_file() {
            continue;
        }
        if fs::remove_file(&path).is_ok() {
            removed += 1;
        }
    }
    removed
}

fn stop_local_standby_best_effort(timeout: Duration) -> bool {
    matches!(
        crate::run_state::stop_local_agent(timeout),
        Ok(
            crate::run_state::LocalStopOutcome::StoppedGracefully { .. }
                | crate::run_state::LocalStopOutcome::ForceTerminated { .. }
        )
    )
}

fn remove_island_from_cluster_toml(config_path: &Path, island_id: &str) -> Result<bool> {
    if !config_path.is_file() {
        return Ok(false);
    }
    if config_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"))
    {
        bail!(
            "`accord link rm` only edits `.toml` cluster configs (got {})",
            config_path.display()
        );
    }
    let existing = fs::read_to_string(config_path)
        .with_context(|| format!("failed to read {}", config_path.display()))?;
    let stripped_island = strip_island_sections(&existing, island_id);
    let cleaned = strip_island_from_group_arrays(&stripped_island, island_id);
    if cleaned == existing {
        return Ok(false);
    }
    let _ = ClusterConfig::parse_accord_toml(&cleaned)
        .and_then(|c| c.validate())
        .with_context(|| {
            format!(
                "refusing to write {}: config failed validation after removing island '{island_id}'",
                config_path.display()
            )
        })?;
    write_text_atomic(config_path, &cleaned)?;
    Ok(true)
}

/// `accord link out [host_id]` (alias `leave`) — Worker self-leave ONLY.
///
/// Removes the targeted Host (or sole paired Host) from local `agent_state.json`, safely cleans
/// `.part.*` temp files, and stops the local standby `agent` if no paired Hosts remain.
/// NEVER modifies `HostKeystore` and NEVER sends remote RPC.
pub fn run_link_out(args: LinkOutArgs) -> Result<()> {
    let timeout = Duration::from_millis(args.timeout_ms.max(200));
    let Some(mut state) = AgentState::load()? else {
        bail!(
            "this machine has no active worker link (agent_state.json not found). \
             To remove a paired worker from a Host roster, run `accord link rm <island|#slot>`."
        );
    };

    let target_host = args
        .island
        .as_deref()
        .or(args.group.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let target_hosts: Vec<String> = if args.all {
        state.hosts.keys().cloned().collect()
    } else if let Some(h) = target_host {
        ensure!(is_safe_ident(h), "invalid host_id {h:?}");
        if !state.hosts.contains_key(h) {
            let linked: Vec<&str> = state.hosts.keys().map(String::as_str).collect();
            let list = if linked.is_empty() { "(none)".to_string() } else { linked.join(", ") };
            bail!("worker is not linked to host '{h}' (currently linked: {list})");
        }
        vec![h.to_string()]
    } else if state.hosts.len() == 1 {
        state.hosts.keys().cloned().collect()
    } else if state.hosts.len() > 1 {
        let linked: Vec<&str> = state.hosts.keys().map(String::as_str).collect();
        bail!(
            "this worker is linked to {} hosts ({}); specify `<host_id>` or pass `--all` to leave",
            linked.len(),
            linked.join(", ")
        );
    } else {
        Vec::new()
    };

    let mut worker_left = Vec::with_capacity(target_hosts.len());
    for hid in target_hosts {
        if let Some(entry) = state.remove_host(&hid) {
            worker_left.push(LeftWorkerHost {
                host_id: entry.host_id.clone(),
                island_id: entry.island_id.clone(),
                cleaned_part_files: clean_part_temp_files(Path::new(&entry.cache_dir)),
            });
        }
    }
    let worker_state_deleted = !state.save_or_remove()?;
    let local_agent_stopped = worker_state_deleted && stop_local_standby_best_effort(timeout);
    let report = LinkOutReport { worker_left, worker_state_deleted, local_agent_stopped };
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    for w in &report.worker_left {
        println!("Left host '{}' (was island '{}', cleaned {} temp file(s))", w.host_id, w.island_id, w.cleaned_part_files);
    }
    if report.worker_state_deleted { println!("Removed empty agent_state.json."); }
    if report.worker_left.is_empty() { println!("No linked hosts found to leave."); }
    Ok(())
}

/// `accord link rm <island|#slot|--all>` (alias `remove`) — Host local roster removal ONLY.
///
/// Removes matching remote island(s) from `HostKeystore`, strips `[islands.<id>]` + subtables
/// and `[groups.*].islands` references from cluster `.toml` (validated before atomic write),
/// and NEVER sends remote RPC. Never removes `host_island`.
pub fn run_link_rm(args: LinkRmArgs) -> Result<()> {
    ensure!(args.island.is_some() || args.all, "specify an island ID or `#<slot>` (or pass `--all`) to remove paired workers");
    let config_path = match args.config {
        Some(p) => p,
        None => resolve_cluster_config_path(None, None)?.unwrap_or(default_cluster_config_path()?),
    };
    let loaded_norm = if config_path.is_file() {
        Some(ClusterConfig::load_path(&config_path)?.validate()?)
    } else {
        None
    };
    let host_island = loaded_norm.as_ref().map(|n| n.host_island.clone()).unwrap_or_else(|| "host_main".to_string());
    let mut ks = HostKeystore::load_or_init(&host_island)?;

    let targets: Vec<String> = if let Some(ref raw_sel) = args.island {
        let trimmed = raw_sel.trim();
        ensure!(!trimmed.is_empty(), "island selector must not be empty");
        let resolved = if let Some(id) = ks.resolve_island_selector(trimmed) {
            id
        } else if let Some(slot_str) = trimmed.strip_prefix('#') {
            let slot: u32 = slot_str.parse().with_context(|| format!("invalid slot selector {trimmed:?} (expected #<number>)"))?;
            bail!("no paired island found at slot #{slot}");
        } else {
            ensure!(
                is_safe_ident(trimmed),
                "invalid island identifier {trimmed:?}: allowed [A-Za-z0-9_-]{{1,64}} (ASCII letters, digits, '_', '-') or '#<slot>'"
            );
            trimmed.to_string()
        };
        ensure!(resolved != host_island && resolved != ks.host_id, "cannot remove local host island '{host_island}'");
        let in_ks = ks.all_islands().contains_key(&resolved);
        let in_cfg = loaded_norm.as_ref().is_some_and(|n| n.islands.contains_key(&resolved));
        ensure!(in_ks || in_cfg, "island '{resolved}' is not paired or defined in {}", config_path.display());
        vec![resolved]
    } else {
        let mut ids: BTreeSet<String> = ks.all_islands().keys().cloned().collect();
        if let Some(ref norm) = loaded_norm { ids.extend(norm.islands.keys().cloned()); }
        ids.remove(&host_island);
        ids.remove(&ks.host_id);
        ids.into_iter().collect()
    };

    let mut removed = Vec::with_capacity(targets.len());
    for island_id in targets {
        let snap = ks.all_islands().get(&island_id).cloned();
        let removed_from_toml = remove_island_from_cluster_toml(&config_path, &island_id)?;
        let removed_from_keystore = ks.remove_island(&island_id).is_some();
        if removed_from_keystore { ks.save()?; }
        removed.push(RemovedHostPeer {
            island_id,
            slot_num: snap.as_ref().and_then(|e| e.slot_num),
            address: snap.as_ref().map(|e| e.address.to_string()),
            removed_from_toml,
            removed_from_keystore,
        });
    }

    let report = LinkRmReport { removed };
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    for r in &report.removed {
        let slot_tag = r.slot_num.map(|n| format!("#{n} ")).unwrap_or_default();
        println!("Removed {slot_tag}'{}' from local Host roster.", r.island_id);
    }
    if report.removed.is_empty() { println!("No paired workers found to remove."); }
    Ok(())
}

fn build_link_ls_report(args: &LinkLsArgs) -> Result<LinkLsReport> {
    if let Some(ref g) = args.group {
        ensure!(is_safe_ident(g), "invalid group name {g:?}");
    }
    let ks = HostKeystore::file_path()?.exists().then(|| HostKeystore::load_or_init("host_main")).transpose()?;
    let norm = load_optional_cluster_config(args.config.as_deref(), args.group.as_deref())?;

    let mut cfg_islands: BTreeSet<String> = BTreeSet::new();
    let mut island_groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    if let Some(ref n) = norm {
        cfg_islands.extend(n.islands.keys().filter(|id| *id != &n.host_island).cloned());
        for (gname, gcfg) in &n.groups {
            for isl in &gcfg.islands {
                island_groups.entry(isl.clone()).or_default().push(gname.clone());
            }
        }
    }
    let group_filter: Option<BTreeSet<String>> = args.group.as_deref().and_then(|g| {
        norm.as_ref().and_then(|n| n.groups.get(g)).map(|gc| gc.islands.iter().cloned().collect())
    });

    let mut host_links = Vec::new();
    if let Some(ref k) = ks {
        for (id, entry) in k.all_islands() {
            if group_filter.as_ref().is_some_and(|allowed| !allowed.contains(id)) { continue; }
            host_links.push(HostLinkRow {
                slot_num: entry.slot_num,
                island_id: id.clone(),
                hostname: entry.hostname.clone(),
                address: entry.address.to_string(),
                in_config: cfg_islands.contains(id),
                groups: island_groups.get(id).cloned().unwrap_or_default(),
            });
        }
        host_links.sort_by(|a, b| {
            a.slot_num
                .unwrap_or(u32::MAX)
                .cmp(&b.slot_num.unwrap_or(u32::MAX))
                .then_with(|| a.island_id.cmp(&b.island_id))
        });
    }

    let mut worker_links = Vec::new();
    if let Some(agent_state) = AgentState::load()? {
        for entry in agent_state.active_hosts() {
            worker_links.push(WorkerLinkRow {
                host_id: entry.host_id.clone(),
                island_id: entry.island_id.clone(),
                cache_dir: entry.cache_dir.clone(),
                is_last_host: agent_state.last_host.as_deref() == Some(entry.host_id.as_str()),
            });
        }
    }
    Ok(LinkLsReport { host_id: ks.map(|k| k.host_id), host_links, worker_links })
}

fn host_link_label(row: &HostLinkRow) -> String {
    match row
        .hostname
        .as_deref()
        .filter(|h| !is_placeholder_hostname(h) && !h.eq_ignore_ascii_case(&row.island_id))
    {
        Some(h) => format!("{} ({h})", row.island_id),
        None => row.island_id.clone(),
    }
}

fn format_link_ls_human(report: &LinkLsReport, style: Style) -> String {
    use std::fmt::Write as _;

    let mut out = String::new();
    if report.host_links.is_empty() && report.worker_links.is_empty() {
        let _ = writeln!(out, "No linked peers or hosts found.");
        let _ = writeln!(out, "  Host   : run `accord link open` to pair workers.");
        let _ = writeln!(
            out,
            "  Worker : run `accord link into <host-ip> [paircode]` to join a Host."
        );
        return out;
    }
    if !report.host_links.is_empty() {
        let _ = writeln!(
            out,
            "{} (host_id={}):",
            style.bold("Host paired islands"),
            report.host_id.as_deref().unwrap_or("host_main")
        );
        let slots: Vec<String> = report
            .host_links
            .iter()
            .map(|r| r.slot_num.map(|n| format!("#{n}")).unwrap_or_else(|| "#-".to_string()))
            .collect();
        let labels: Vec<String> = report.host_links.iter().map(host_link_label).collect();
        let slot_w = slots.iter().map(|s| s.chars().count()).max().unwrap_or(2).max(2);
        let label_w = labels.iter().map(|s| s.chars().count()).max().unwrap_or(8).max(8);
        let addr_w = report
            .host_links
            .iter()
            .map(|r| r.address.chars().count())
            .max()
            .unwrap_or(15)
            .max(15);
        for ((row, slot), label) in report.host_links.iter().zip(&slots).zip(&labels) {
            let label_col = pad_right_visible(label, label_w, label);
            let addr_col = pad_right_visible(&row.address, addr_w, &style.dim(&row.address));
            let cfg_tag = if row.in_config {
                style.green("[toml:ok]")
            } else {
                style.yellow("[toml:missing]")
            };
            let grp_tag = if row.groups.is_empty() {
                String::new()
            } else {
                format!("  groups=[{}]", row.groups.join(", "))
            };
            let _ = writeln!(
                out,
                "  {slot:>slot_w$}  {label_col}  {addr_col}  {cfg_tag}{grp_tag}"
            );
        }
    }
    if !report.worker_links.is_empty() {
        let _ = writeln!(out, "{}:", style.bold("Worker linked hosts"));
        for row in &report.worker_links {
            let star = if row.is_last_host { "*" } else { " " };
            let _ = writeln!(
                out,
                "  {star} host='{}'  island='{}'  cache={}",
                row.host_id, row.island_id, row.cache_dir
            );
        }
    }
    out
}

/// `accord link ls` (alias `list`): display paired Host islands (with groups) and Worker linked hosts.
pub fn run_link_ls(args: LinkLsArgs) -> Result<()> {
    let report = build_link_ls_report(&args)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    print!("{}", format_link_ls_human(&report, Style::for_stdout(false)));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keystore::{AgentHostEntry, PairedIslandEntry};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    fn make_tmp_home(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "accord_link_manage_{tag}_{}_{}",
            std::process::id(),
            TEST_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn strip_island_sections_and_group_arrays_preserves_siblings_and_validates() {
        let src = r#"[cluster]
host = "host_main"
leader = "host_main.gpu1"

[islands.host_main]
address = "127.0.0.1:30550"
[islands.host_main.units]
gpu1_vram = { use = true, budget = "8GiB" }

[islands.worker_1] # comment
address = "192.0.2.11:30550"
[islands.worker_1.units]
sys_ram = { use = true, budget = "16GiB", by = "cpu" }
[islands.worker_1.tune]
max_chunk = "256"

[islands.worker_10]
address = "192.0.2.20:30550"
[islands.worker_10.units]
sys_ram = { use = true, budget = "16GiB", by = "cpu" }

[groups.duo]
islands = ["worker_1", "worker_10"] # keep worker_10

[groups.solo]
islands = [
  "worker_1",
]
"#;
        let stripped = strip_island_sections(src, "worker_1");
        let cleaned = strip_island_from_group_arrays(&stripped, "worker_1");
        assert!(!cleaned.contains("[islands.worker_1]"), "got:\n{cleaned}");
        assert!(!cleaned.contains("[islands.worker_1.units]"));
        assert!(!cleaned.contains("[islands.worker_1.tune]"));
        assert!(cleaned.contains("[islands.host_main]"));
        assert!(cleaned.contains("[islands.worker_10]"));
        let norm = ClusterConfig::parse_accord_toml(&cleaned)
            .unwrap()
            .validate()
            .unwrap();
        assert!(norm.islands.contains_key("host_main"));
        assert!(norm.islands.contains_key("worker_10"));
        assert!(!norm.islands.contains_key("worker_1"));
        assert_eq!(norm.groups["duo"].islands, vec!["worker_10"]);
        assert!(norm.groups["solo"].islands.is_empty());
    }

    #[test]
    fn replace_island_base_sections_updates_in_place_and_keeps_tune_and_groups() {
        let src = r#"[cluster]
host = "host_main"
leader = "host_main.gpu1"

[islands.host_main]
address = "127.0.0.1:30550"
[islands.host_main.units]
gpu1_vram = { use = true, budget = "8GiB" }

[islands.worker_1]
address = "192.0.2.11:30550"
[islands.worker_1.units]
sys_ram = { use = true, budget = "8GiB", by = "cpu" }
[islands.worker_1.tune]
max_chunk = "256"

[groups.duo]
islands = ["worker_1"]
"#;
        let replacement = "[islands.worker_1]\naddress = \"192.0.2.99:30550\"\n[islands.worker_1.units]\nsys_ram = { use = true, budget = \"24GiB\", by = \"cpu\" }\n";
        let updated = replace_island_base_sections(src, "worker_1", replacement);
        assert_eq!(updated.matches("[islands.worker_1]").count(), 1);
        assert!(updated.contains("192.0.2.99:30550"));
        assert!(!updated.contains("192.0.2.11:30550"));
        assert!(updated.contains("[islands.worker_1.tune]"));
        let norm = ClusterConfig::parse_accord_toml(&updated)
            .unwrap()
            .validate()
            .unwrap();
        assert_eq!(norm.islands["worker_1"].address, "192.0.2.99:30550");
        assert_eq!(norm.islands["worker_1"].tune["max_chunk"], "256");
        assert_eq!(norm.groups["duo"].islands, vec!["worker_1"]);
    }

    #[test]
    fn link_rm_removes_by_slot_and_all_strips_groups_and_protects_host_without_rpc() {
        let _guard = crate::ux_e2e_tests::ACCORD_HOME_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = make_tmp_home("host_rm");
        let prev_home = std::env::var_os("ACCORD_HOME");
        // SAFETY: serialized by ACCORD_HOME_LOCK.
        unsafe { std::env::set_var("ACCORD_HOME", &dir) };

        let cfg = default_cluster_config_path().unwrap();
        fs::write(
            &cfg,
            r#"[cluster]
host = "host_main"
leader = "host_main.gpu1"

[islands.host_main]
address = "127.0.0.1:30550"
[islands.host_main.units]
gpu1_vram = { use = true, budget = "8GiB" }

[islands.worker_1]
address = "192.0.2.11:30550"
[islands.worker_1.units]
sys_ram = { use = true, budget = "16GiB", by = "cpu" }
[islands.worker_1.tune]
max_chunk = "256"

[islands.worker_2]
address = "192.0.2.12:30550"
[islands.worker_2.units]
sys_ram = { use = true, budget = "16GiB", by = "cpu" }

[groups.duo]
islands = ["worker_1", "worker_2"]
"#,
        )
        .unwrap();

        let mut ks = HostKeystore::new("host_main");
        ks.upsert_island(PairedIslandEntry {
            island_id: "worker_1".into(),
            address: "192.0.2.11:30550".parse().unwrap(),
            secret_hex: "11".repeat(32),
            cache_dir: String::new(),
            slot_num: Some(1),
            hostname: Some("mini-1".into()),
        });
        ks.upsert_island(PairedIslandEntry {
            island_id: "worker_2".into(),
            address: "192.0.2.12:30550".parse().unwrap(),
            secret_hex: "22".repeat(32),
            cache_dir: String::new(),
            slot_num: Some(2),
            hostname: Some("mini-2".into()),
        });
        ks.save().unwrap();

        // Bare `link rm` is refused.
        assert!(
            run_link_rm(LinkRmArgs {
                island: None,
                config: None,
                all: false,
                json: true,
            })
            .is_err()
        );

        // Removing `host_main` is refused.
        assert!(
            run_link_rm(LinkRmArgs {
                island: Some("host_main".into()),
                config: None,
                all: false,
                json: true,
            })
            .is_err()
        );

        // Remove `#1` -> removes worker_1 from keystore, TOML, and [groups.duo].islands.
        run_link_rm(LinkRmArgs {
            island: Some("#1".into()),
            config: None,
            all: false,
            json: true,
        })
        .unwrap();

        let ks_after = HostKeystore::load_or_init("host_main").unwrap();
        assert!(!ks_after.all_islands().contains_key("worker_1"));
        assert!(ks_after.all_islands().contains_key("worker_2"));
        let parsed = ClusterConfig::load_path(&cfg).unwrap().validate().unwrap();
        assert!(!parsed.islands.contains_key("worker_1"));
        assert!(parsed.islands.contains_key("worker_2"));
        assert_eq!(parsed.groups["duo"].islands, vec!["worker_2"]);

        // `link ls` shows remaining worker_2 with group `duo` and never leaks secrets.
        let ls_rep = build_link_ls_report(&LinkLsArgs {
            group: None,
            config: None,
            json: true,
        })
        .unwrap();
        assert_eq!(ls_rep.host_links.len(), 1);
        assert_eq!(ls_rep.host_links[0].island_id, "worker_2");
        assert_eq!(ls_rep.host_links[0].groups, vec!["duo".to_string()]);
        let ls_json = serde_json::to_string(&ls_rep).unwrap();
        assert!(!ls_json.contains(&"22".repeat(32)));

        // `link rm --all` removes worker_2 while keeping host_main.
        run_link_rm(LinkRmArgs {
            island: None,
            config: None,
            all: true,
            json: true,
        })
        .unwrap();
        let ks_final = HostKeystore::load_or_init("host_main").unwrap();
        assert!(ks_final.all_islands().is_empty());
        let parsed_final = ClusterConfig::load_path(&cfg).unwrap().validate().unwrap();
        assert!(parsed_final.islands.contains_key("host_main"));
        assert_eq!(parsed_final.islands.len(), 1);
        assert!(parsed_final.groups["duo"].islands.is_empty());

        match prev_home {
            Some(v) => unsafe { std::env::set_var("ACCORD_HOME", v) },
            None => unsafe { std::env::remove_var("ACCORD_HOME") },
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn link_out_is_worker_only_enforces_multi_host_selection_and_cleans_only_part_files() {
        let _guard = crate::ux_e2e_tests::ACCORD_HOME_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = make_tmp_home("worker_out");
        let prev_home = std::env::var_os("ACCORD_HOME");
        // SAFETY: serialized by ACCORD_HOME_LOCK.
        unsafe { std::env::set_var("ACCORD_HOME", &dir) };

        // 1. Host-only machine (no agent_state.json) guides user to `accord link rm`.
        let err_no_agent = run_link_out(LinkOutArgs {
            island: None,
            group: None,
            all: false,
            timeout_ms: 200,
            json: false,
        })
        .unwrap_err()
        .to_string();
        assert!(
            err_no_agent.contains("accord link rm"),
            "expected guidance to link rm, got: {err_no_agent}"
        );

        let cache_dir = dir.join("cache");
        fs::create_dir_all(&cache_dir).unwrap();
        let part_file = cache_dir.join(".part.1234.1");
        let real_slice = cache_dir.join("model_slice.gguf");
        fs::write(&part_file, b"partial").unwrap();
        fs::write(&real_slice, b"keep-me").unwrap();

        // Also seed a HostKeystore to prove `link out` NEVER touches it!
        let mut ks = HostKeystore::new("host_local");
        ks.upsert_island(PairedIslandEntry {
            island_id: "peer_keep".into(),
            address: "192.0.2.50:30550".parse().unwrap(),
            secret_hex: "cc".repeat(32),
            cache_dir: String::new(),
            slot_num: Some(1),
            hostname: Some("keep-box".into()),
        });
        ks.save().unwrap();

        let mut st = AgentState::from_host_entry(AgentHostEntry {
            host_id: "host_home".into(),
            island_id: "worker_1".into(),
            secret_hex: "aa".repeat(32),
            cache_dir: cache_dir.to_string_lossy().into_owned(),
        });
        st.upsert_host(AgentHostEntry {
            host_id: "host_work".into(),
            island_id: "worker_w".into(),
            secret_hex: "bb".repeat(32),
            cache_dir: cache_dir.to_string_lossy().into_owned(),
        });
        st.save().unwrap();

        // 2. With >1 hosts and neither target nor `--all`, returns actionable error listing hosts.
        let ambig_err = run_link_out(LinkOutArgs {
            island: None,
            group: None,
            all: false,
            timeout_ms: 200,
            json: false,
        })
        .unwrap_err()
        .to_string();
        assert!(
            ambig_err.contains("host_home") && ambig_err.contains("host_work"),
            "expected host list in ambiguity error, got: {ambig_err}"
        );

        // 3. Leave `host_work` only: `host_home` remains, `.part.*` cleaned, `.gguf` untouched.
        run_link_out(LinkOutArgs {
            island: Some("host_work".into()),
            group: None,
            all: false,
            timeout_ms: 200,
            json: true,
        })
        .unwrap();
        assert!(!part_file.exists(), ".part.* temp file must be removed");
        assert!(real_slice.exists(), ".gguf files must never be removed");
        let remaining = AgentState::load().unwrap().expect("host_home still present");
        assert_eq!(remaining.active_hosts().len(), 1);
        assert!(remaining.find_by_host("host_home").is_some());

        // 4. With sole host remaining, bare `link out` removes it and deletes agent_state.json.
        run_link_out(LinkOutArgs {
            island: None,
            group: None,
            all: false,
            timeout_ms: 200,
            json: true,
        })
        .unwrap();
        assert!(!dir.join("agent_state.json").exists());
        assert!(AgentState::load().unwrap().is_none());

        // HostKeystore MUST remain completely untouched!
        let ks_after = HostKeystore::load_or_init("host_local").unwrap();
        assert!(ks_after.all_islands().contains_key("peer_keep"));

        match prev_home {
            Some(v) => unsafe { std::env::set_var("ACCORD_HOME", v) },
            None => unsafe { std::env::remove_var("ACCORD_HOME") },
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn link_ls_aligns_combined_labels_and_addresses_with_and_without_hostname() {
        let report = LinkLsReport {
            host_id: Some("host_main".into()),
            host_links: vec![
                HostLinkRow {
                    slot_num: Some(1),
                    island_id: "np3".into(),
                    hostname: Some("Metroid".into()),
                    address: "127.0.0.1:30560".into(),
                    in_config: true,
                    groups: Vec::new(),
                },
                HostLinkRow {
                    slot_num: Some(4),
                    island_id: "default".into(),
                    hostname: Some("default".into()),
                    address: "198.51.100.2:30550".into(),
                    in_config: true,
                    groups: Vec::new(),
                },
                HostLinkRow {
                    slot_num: Some(5),
                    island_id: "android-worker".into(),
                    hostname: None,
                    address: "203.0.113.42:30550".into(),
                    in_config: false,
                    groups: vec!["mobile".into()],
                },
            ],
            worker_links: Vec::new(),
        };

        let rendered = format_link_ls_human(&report, Style::plain());
        assert!(!rendered.contains('\x1b'));
        let rows: Vec<&str> = rendered.lines().skip(1).collect();
        assert_eq!(rows.len(), 3, "rendered:\n{rendered}");

        // Address column starts at the exact same character index across all rows.
        let addr_cols: Vec<usize> = rows
            .iter()
            .zip(["127.0.0.1:30560", "198.51.100.2:30550", "203.0.113.42:30550"])
            .map(|(line, addr)| line.find(addr).unwrap_or_else(|| panic!("missing {addr} in {line}")))
            .collect();
        assert!(
            addr_cols.windows(2).all(|w| w[0] == w[1]),
            "address column misaligned ({addr_cols:?}):\n{rendered}"
        );

        // Status tag `[toml:...]` also starts at the exact same column across all rows.
        let tag_cols: Vec<usize> = rows
            .iter()
            .map(|line| line.find("[toml:").unwrap_or_else(|| panic!("missing tag in {line}")))
            .collect();
        assert!(
            tag_cols.windows(2).all(|w| w[0] == w[1]),
            "status tag column misaligned ({tag_cols:?}):\n{rendered}"
        );
    }
}
