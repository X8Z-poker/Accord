//! CLI island selection (`--local`, `-g/--group`, `--only`, `--exclude`) and 2-tier remote
//! `ACRD` protocol / CLI version compatibility checks for `accord up`.
//!
//! - **Inputs**: [`NormalizedCluster`], optional [`HostKeystore`], [`IslandSelectionFilter`], and
//!   remote `Probe` protocol/CLI version strings.
//! - **Outputs**: filtered [`NormalizedCluster`] + [`IslandSelectionOutcome`], and compatibility
//!   warnings or fail-closed version errors.
//! - **Invariants**:
//!   - Local host island and cluster leader island can never be excluded by selection filters.
//!   - Incompatible `ACRD` `major.minor` versions always fail closed with an actionable hint.

use super::build_filtered_cluster_excluding;
use crate::keystore::HostKeystore;
use crate::version_compat::parse_major_minor;
pub use crate::version_compat::{
    LOCAL_ACRD_PROTOCOL as LOCAL_ACRD_PROTOCOL_VERSION, LOCAL_CLI_VERSION,
};
use accord_config::NormalizedCluster;
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};

/// Perform a 2-tier version compatibility check against a probed remote island.
///
/// - Tier 1 (fail-closed `Err`): when `remote_acrd` is present and its `major.minor` does not
///   match `local_acrd` (or is malformed), returns an error with an actionable update `Hint:`.
/// - Tier 2 (`Ok(Some(warning))`): when `ACRD` `major.minor` matches (or is omitted by an older
///   peer) and `remote_cli` differs from the local `accord` CLI version (`CARGO_PKG_VERSION`).
/// - Compatible (`Ok(None)`): when versions match or an older peer omits optional fields.
pub fn check_remote_protocol_compat(
    island_id: &str,
    local_acrd: &str,
    remote_acrd: Option<&str>,
    remote_cli: Option<&str>,
) -> Result<Option<String>> {
    check_remote_protocol_compat_with_cli(
        island_id,
        local_acrd,
        LOCAL_CLI_VERSION,
        remote_acrd,
        remote_cli,
    )
}

/// Same as [`check_remote_protocol_compat`] with an explicit `local_cli` version string.
pub fn check_remote_protocol_compat_with_cli(
    island_id: &str,
    local_acrd: &str,
    local_cli: &str,
    remote_acrd: Option<&str>,
    remote_cli: Option<&str>,
) -> Result<Option<String>> {
    let Some((local_major, local_minor)) = parse_major_minor(local_acrd) else {
        bail!(
            "invalid local ACRD protocol version {local_acrd:?} while checking remote island '{island_id}'\n\
             Hint: reinstall Accord so local protocol metadata is valid."
        );
    };

    if let Some(raw_remote_acrd) = remote_acrd {
        let trimmed = raw_remote_acrd.trim();
        let Some((remote_major, remote_minor)) = parse_major_minor(trimmed) else {
            bail!(
                "remote island '{island_id}' reported an unrecognized ACRD protocol version {trimmed:?} \
                 (local requires {local_major}.{local_minor}.x)\n\
                 Hint: update Accord on '{island_id}' and this Host so both machines run compatible ACRD {local_major}.{local_minor}.x."
            );
        };

        if (remote_major, remote_minor) != (local_major, local_minor) {
            bail!(
                "incompatible ACRD protocol version on remote island '{island_id}': \
                 remote is {trimmed}, local Host is {local_acrd}\n\
                 Hint: update Accord on '{island_id}' (or this Host) so both machines speak ACRD {local_major}.{local_minor}.x."
            );
        }
    }

    let local_cli_norm = local_cli.trim();
    if let Some(remote_cli_norm) = remote_cli.map(str::trim).filter(|s| !s.is_empty())
        && remote_cli_norm != local_cli_norm
    {
        let proto_label = remote_acrd
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(local_acrd);
        return Ok(Some(format!(
            "warning: remote island '{island_id}' runs Accord CLI {remote_cli_norm} \
             (local is {local_cli_norm}); ACRD protocol {proto_label} is compatible, continuing."
        )));
    }

    Ok(None)
}

/// Explicit CLI island selection filter for `accord up` (`--local`, `-g`, `--only`, `--exclude`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IslandSelectionFilter {
    pub local_only: bool,
    pub group: Option<String>,
    pub only: Vec<String>,
    pub exclude: Vec<String>,
}

/// Summary of the resolved island selection applied before dialing remote islands.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IslandSelectionOutcome {
    pub label: String,
    pub excluded_islands: Vec<String>,
}

fn split_selector_tokens(raw_list: &[String], flag_name: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for raw in raw_list {
        for piece in raw.split(',') {
            let trimmed = piece.trim();
            ensure!(
                !trimmed.is_empty(),
                "empty island selector in {flag_name} ({raw:?})"
            );
            out.push(trimmed.to_string());
        }
    }
    Ok(out)
}

fn format_available_cluster_islands(
    norm: &NormalizedCluster,
    ks_entries: &std::collections::BTreeMap<String, crate::keystore::PairedIslandEntry>,
) -> String {
    norm.islands
        .keys()
        .map(|id| match ks_entries.get(id).and_then(|e| e.slot_num) {
            Some(slot) => format!("{id} (#{slot})"),
            None if id == &norm.host_island => format!("{id} (host)"),
            None => id.clone(),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn resolve_selection_token(
    tok: &str,
    norm: &NormalizedCluster,
    ks_entries: &std::collections::BTreeMap<String, crate::keystore::PairedIslandEntry>,
    flag_name: &str,
) -> Result<String> {
    if let Some(slot_raw) = tok.strip_prefix('#') {
        let slot: u32 = slot_raw.parse().with_context(|| {
            format!("invalid slot selector {tok:?} in {flag_name} (expected '#<number>')")
        })?;
        let Some((id, _)) = ks_entries.iter().find(|(_, e)| e.slot_num == Some(slot)) else {
            bail!(
                "unknown slot '#{slot}' in {flag_name} (available islands: {})",
                format_available_cluster_islands(norm, ks_entries)
            );
        };
        ensure!(
            norm.islands.contains_key(id),
            "paired slot '#{slot}' ({id}) in {flag_name} is not defined in cluster config (available: {})",
            format_available_cluster_islands(norm, ks_entries)
        );
        return Ok(id.clone());
    }
    ensure!(
        norm.islands.contains_key(tok),
        "unknown island '{tok}' in {flag_name} (available islands: {})",
        format_available_cluster_islands(norm, ks_entries)
    );
    Ok(tok.to_string())
}

/// Apply `--local`, `-g/--group`, `--only`, and `--exclude` island selection to `norm`
/// before any remote TCP connections are dialed.
///
/// Precedence: `local_only` > `only` > effective group (`filter.group` > `norm.active_group`,
/// unless `"all"`) > all enabled islands, then subtract `exclude`.
pub fn apply_island_selection_filter(
    norm: &NormalizedCluster,
    keystore: Option<&HostKeystore>,
    filter: &IslandSelectionFilter,
) -> Result<(NormalizedCluster, IslandSelectionOutcome)> {
    let only_tokens = split_selector_tokens(&filter.only, "--only")?;
    let exclude_tokens = split_selector_tokens(&filter.exclude, "--exclude")?;

    let cli_group = match filter.group.as_deref() {
        Some(raw) => {
            let trimmed = raw.trim();
            ensure!(!trimmed.is_empty(), "-g/--group must not be empty");
            Some(trimmed)
        }
        None => None,
    };
    let cli_group_is_all = cli_group.is_some_and(|g| g.eq_ignore_ascii_case("all"));
    let cli_group_named = cli_group.filter(|g| !g.eq_ignore_ascii_case("all"));

    ensure!(
        !(filter.local_only && !only_tokens.is_empty()),
        "cannot combine --local with --only"
    );
    ensure!(
        !(filter.local_only && cli_group_named.is_some()),
        "cannot combine --local with -g/--group (pass -g all or omit -g)"
    );
    ensure!(
        !(!only_tokens.is_empty() && cli_group.is_some()),
        "cannot combine --only with -g/--group"
    );

    let empty_ks = BTreeMap::new();
    let ks_entries = keystore.map_or(&empty_ks, HostKeystore::all_islands);

    let mut only_ids = Vec::with_capacity(only_tokens.len());
    let mut only_seen = BTreeSet::new();
    for tok in &only_tokens {
        let id = resolve_selection_token(tok, norm, ks_entries, "--only")?;
        if only_seen.insert(id.clone()) {
            only_ids.push(id);
        }
    }

    let mut exclude_ids = BTreeSet::new();
    for tok in &exclude_tokens {
        let id = resolve_selection_token(tok, norm, ks_entries, "--exclude")?;
        exclude_ids.insert(id);
    }
    ensure!(
        !exclude_ids.contains(&norm.host_island),
        "cannot exclude local host island '{}'",
        norm.host_island
    );

    let mut selected: BTreeSet<String> = BTreeSet::new();
    selected.insert(norm.host_island.clone());

    let base_label = if filter.local_only {
        "local".to_string()
    } else if !only_ids.is_empty() {
        for id in &only_ids {
            selected.insert(id.clone());
        }
        format!("only:{}", only_tokens.join(","))
    } else {
        let eff_group = if cli_group_is_all {
            None
        } else {
            cli_group_named.or_else(|| {
                norm.active_group
                    .as_deref()
                    .map(str::trim)
                    .filter(|g| !g.is_empty() && !g.eq_ignore_ascii_case("all"))
            })
        };
        if let Some(group_name) = eff_group {
            let Some(group_cfg) = norm.groups.get(group_name) else {
                let defined: Vec<&str> = norm.groups.keys().map(String::as_str).collect();
                let list = if defined.is_empty() {
                    "(none)".to_string()
                } else {
                    defined.join(", ")
                };
                bail!(
                    "unknown group '{group_name}' (defined groups: {list})\n\
                     Hint: define it with `accord group set {group_name} <islands...>` or pass `-g all`."
                );
            };
            for id in &group_cfg.islands {
                if norm.islands.contains_key(id) {
                    selected.insert(id.clone());
                }
            }
            group_name.to_string()
        } else {
            for (id, isl) in &norm.islands {
                if isl.enabled {
                    selected.insert(id.clone());
                }
            }
            "all".to_string()
        }
    };

    for ex in &exclude_ids {
        selected.remove(ex);
    }

    if !selected.contains(&norm.leader_island) {
        if exclude_ids.contains(&norm.leader_island) {
            bail!(
                "cannot exclude cluster leader island '{}' (leader is '{}')",
                norm.leader_island,
                norm.leader_id()
            );
        }
        bail!(
            "selected islands exclude cluster leader island '{}' (leader is '{}'); \
             include '{}' or update [cluster].leader in cluster.toml",
            norm.leader_island,
            norm.leader_id(),
            norm.leader_island
        );
    }

    let excluded_islands: Vec<String> = norm
        .islands
        .keys()
        .filter(|id| !selected.contains(id.as_str()))
        .cloned()
        .collect();
    let excluded_set: BTreeSet<String> = excluded_islands.iter().cloned().collect();
    let filtered = build_filtered_cluster_excluding(norm, &excluded_set);

    let label = if exclude_tokens.is_empty() {
        base_label
    } else {
        format!("{base_label},-{}", exclude_tokens.join(",-"))
    };

    Ok((
        filtered,
        IslandSelectionOutcome {
            label,
            excluded_islands,
        },
    ))
}
