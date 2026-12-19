//! Human-readable 80–100 column formatting and `--out <dir>` dump helpers for `accord logs`.
//!
//! Role: renders grouped per-island log headers (`=== #slot island_id (next_seq=N, lines=M) ===`),
//! `[source] text` lines, truncation warnings, follow deltas, and safe per-island `.log`/`.json`
//! output files while honoring `term_style::Style` (`NO_COLOR` / non-TTY / `--json`).
//! Inputs: `IslandLogsResult` slices, `SavedLogFile` summaries, target directory, and `Style`.
//! Outputs: plain or styled strings, JSON/NDJSON frames, and written per-island log files.
//! Invariants: validates every filename with `is_safe_ident` before writing under `--out`;
//! `--json` and `Style::plain()` never emit `\x1b` ANSI escape sequences.

use super::{IslandLogsResult, LogsReport, SavedLogFile};
use crate::keystore::is_safe_ident;
use crate::term_style::Style;
use anyhow::{Context, Result, ensure};
use std::fmt::Write as FmtWrite;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

fn format_slot_tag(slot: Option<u32>) -> String {
    match slot {
        Some(s) => format!("#{s}"),
        None => "#-".to_string(),
    }
}

/// Format a grouped single-shot `accord logs` report for human terminals (honoring `Style`).
pub fn format_logs_human_styled(
    results: &[IslandLogsResult],
    saved: &[SavedLogFile],
    style: Style,
) -> String {
    let mut out = String::new();
    if results.is_empty() {
        let _ = writeln!(
            out,
            "{}",
            style.dim("No paired remote islands found. Run 'accord link open' to pair a worker.")
        );
        return out;
    }

    for (idx, item) in results.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let slot_tag = format_slot_tag(item.slot);
        if let Some(ref rsp) = item.response {
            let header = format!(
                "=== {slot_tag} {} (next_seq={}, lines={}) ===",
                item.island_id,
                rsp.next_seq,
                rsp.lines.len()
            );
            let _ = writeln!(out, "{}", style.bold(&header));
            if rsp.truncated {
                let warn = style.yellow("[WARN]");
                let _ = writeln!(
                    out,
                    "  {warn} log output truncated (ring evicted older lines or hit tail/byte cap)"
                );
            }
            if rsp.lines.is_empty() {
                let _ = writeln!(out, "  {}", style.dim("(no log lines)"));
            } else {
                for line in &rsp.lines {
                    let src = format!("[{}]", line.source);
                    let _ = writeln!(out, "{} {}", style.cyan(&src), line.text);
                }
            }
        } else {
            let header = format!("=== {slot_tag} {} (error) ===", item.island_id);
            let _ = writeln!(out, "{}", style.bold(&header));
            let err_msg = item.error.as_deref().unwrap_or("unknown error");
            let _ = writeln!(out, "  {} {err_msg}", style.red("[ERROR]"));
        }
    }

    if !saved.is_empty() {
        out.push('\n');
        write_saved_summary(&mut out, saved, style);
    }
    out
}

/// Format follow-mode incremental poll updates (returns empty string when nothing changed).
pub(crate) fn format_follow_delta_styled(
    results: &[IslandLogsResult],
    multi_island: bool,
    style: Style,
) -> String {
    let mut out = String::new();
    for item in results {
        let slot_tag = format_slot_tag(item.slot);
        if let Some(ref rsp) = item.response {
            if rsp.truncated {
                let warn = style.yellow("[WARN]");
                let _ = writeln!(
                    out,
                    "{warn} {} log output truncated (some lines were evicted before next poll)",
                    item.island_id
                );
            }
            if rsp.lines.is_empty() {
                continue;
            }
            if multi_island {
                let hdr = format!(
                    "=== {slot_tag} {} (+{} lines, next_seq={}) ===",
                    item.island_id,
                    rsp.lines.len(),
                    rsp.next_seq
                );
                let _ = writeln!(out, "{}", style.bold(&hdr));
            }
            for line in &rsp.lines {
                let src = format!("[{}]", line.source);
                let _ = writeln!(out, "{} {}", style.cyan(&src), line.text);
            }
        } else if let Some(ref err) = item.error {
            let _ = writeln!(out, "{} {}: {err}", style.red("[ERROR]"), item.island_id);
        }
    }
    out
}

/// Format a concise summary of files written by `--out <dir>`.
pub(crate) fn write_saved_summary(out: &mut String, saved: &[SavedLogFile], style: Style) {
    let _ = writeln!(out, "{}", style.bold("Saved log files:"));
    for file in saved {
        let _ = writeln!(
            out,
            "  {} ({} lines) -> {}",
            file.island_id,
            file.lines,
            file.path.display()
        );
    }
}

/// Format a complete single-shot `LogsReport` as pretty JSON (guaranteed zero ANSI escapes).
pub fn format_logs_json(report: &LogsReport) -> Result<String> {
    serde_json::to_string_pretty(report).context("serialize LogsReport as JSON")
}

/// Write per-island logs into `<dir>/<island>.log` (or `<dir>/<island>.json` when `json == true`).
///
/// Creates `<dir>` if needed and validates every `island_id` with `is_safe_ident` before writing.
pub fn dump_logs_to_dir(
    dir: &Path,
    results: &[IslandLogsResult],
    json: bool,
) -> Result<Vec<SavedLogFile>> {
    fs::create_dir_all(dir)
        .with_context(|| format!("failed to create log output directory {}", dir.display()))?;
    let mut saved = Vec::with_capacity(results.len());
    for item in results {
        ensure!(
            is_safe_ident(&item.island_id),
            "refusing to write log file for unsafe island_id {:?}",
            item.island_id
        );
        let ext = if json { "json" } else { "log" };
        let path = dir.join(format!("{}.{ext}", item.island_id));
        let line_count = item
            .response
            .as_ref()
            .map(|r| r.lines.len())
            .unwrap_or(0);
        if json {
            let body = serde_json::to_string_pretty(item)
                .with_context(|| format!("serialize log JSON for {}", item.island_id))?;
            fs::write(&path, format!("{body}\n"))
                .with_context(|| format!("failed to write {}", path.display()))?;
        } else {
            let mut body = String::new();
            if let Some(ref rsp) = item.response {
                if rsp.truncated {
                    body.push_str("# [WARN] log output truncated\n");
                }
                for line in &rsp.lines {
                    let _ = writeln!(body, "[{}] {}", line.source, line.text);
                }
            } else if let Some(ref err) = item.error {
                let _ = writeln!(body, "# [ERROR] {err}");
            }
            fs::write(&path, body)
                .with_context(|| format!("failed to write {}", path.display()))?;
        }
        saved.push(SavedLogFile {
            island_id: item.island_id.clone(),
            path,
            lines: line_count,
        });
    }
    Ok(saved)
}

/// Write initial follow-mode files (`<dir>/<island>.log`, or compact 1-line NDJSON
/// `<dir>/<island>.jsonl` when `json == true`) on `polls == 0`.
pub(crate) fn init_follow_dump(
    dir: &Path,
    results: &[IslandLogsResult],
    json: bool,
) -> Result<Vec<SavedLogFile>> {
    if !json {
        return dump_logs_to_dir(dir, results, false);
    }
    fs::create_dir_all(dir)
        .with_context(|| format!("failed to create log output directory {}", dir.display()))?;
    let mut saved = Vec::with_capacity(results.len());
    for item in results {
        ensure!(
            is_safe_ident(&item.island_id),
            "refusing to write log file for unsafe island_id {:?}",
            item.island_id
        );
        let path = dir.join(format!("{}.jsonl", item.island_id));
        let line_count = item.response.as_ref().map(|r| r.lines.len()).unwrap_or(0);
        let line = serde_json::to_string(item)
            .with_context(|| format!("serialize NDJSON frame for {}", item.island_id))?;
        fs::write(&path, format!("{line}\n"))
            .with_context(|| format!("failed to write {}", path.display()))?;
        saved.push(SavedLogFile {
            island_id: item.island_id.clone(),
            path,
            lines: line_count,
        });
    }
    Ok(saved)
}

/// Append newly polled follow updates to `<dir>/<island>.log` or compact 1-line NDJSON frames to
/// `<dir>/<island>.jsonl` (when `json == true`), updating the caller's saved line counts.
pub(crate) fn append_follow_dump(
    dir: &Path,
    results: &[IslandLogsResult],
    json: bool,
    cumulative_counts: &mut std::collections::BTreeMap<String, SavedLogFile>,
) -> Result<()> {
    fs::create_dir_all(dir)
        .with_context(|| format!("failed to create log output directory {}", dir.display()))?;
    for item in results {
        ensure!(
            is_safe_ident(&item.island_id),
            "refusing to write log file for unsafe island_id {:?}",
            item.island_id
        );
        let ext = if json { "jsonl" } else { "log" };
        let path = dir.join(format!("{}.{ext}", item.island_id));
        let Some(ref rsp) = item.response else {
            if json && item.error.is_some() {
                let mut f = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&path)
                    .with_context(|| format!("failed to open {} for append", path.display()))?;
                writeln!(f, "{}", serde_json::to_string(item)?)?;
            }
            continue;
        };
        if rsp.lines.is_empty() && !rsp.truncated {
            continue;
        }
        if json {
            let mut f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .with_context(|| format!("failed to open {} for append", path.display()))?;
            writeln!(f, "{}", serde_json::to_string(item)?)?;
        } else {
            let mut f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .with_context(|| format!("failed to open {} for append", path.display()))?;
            if rsp.truncated {
                writeln!(f, "# [WARN] log output truncated")?;
            }
            for line in &rsp.lines {
                writeln!(f, "[{}] {}", line.source, line.text)?;
            }
        }
        let entry = cumulative_counts
            .entry(item.island_id.clone())
            .or_insert_with(|| SavedLogFile {
                island_id: item.island_id.clone(),
                path,
                lines: 0,
            });
        entry.lines += rsp.lines.len();
    }
    Ok(())
}
