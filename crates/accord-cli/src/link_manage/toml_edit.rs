//! Atomic cluster TOML writer and surgical section/group-array rewrite helpers.
//!
//! Input: existing cluster `.toml` source text, target `island_id`, and replacement blocks.
//! Output: rewritten TOML text preserving unrelated islands, comments, and nested tables,
//! plus atomic temp-file + `sync_all` + `rename` persistence.
//! Invariants: never matches sibling prefixes (e.g. `worker_1` vs `worker_10`); temp files
//! are unlinked on write failure.

use anyhow::Result;
use std::path::Path;

/// Atomically write UTF-8 text via an exclusive temp file + `sync_all()` + `fs::rename()`.
pub(crate) fn write_text_atomic(dest: &Path, content: &str) -> Result<()> {
    crate::fs_atomic::write_text_atomic(dest, content)
}

/// Extract normalized table path segments from a TOML `[a.b.c]` or `[[a.b.c]]` header line.
pub(crate) fn parse_toml_table_header_segments(line: &str) -> Option<Vec<String>> {
    let trimmed = line.trim();
    if !trimmed.starts_with('[') { return None; }
    let (close_pat, rest) = match trimmed.strip_prefix("[[") {
        Some(r) => ("]]", r),
        None => ("]", &trimmed[1..]),
    };
    let (mut in_s, mut in_d, mut esc, mut end_idx) = (false, false, false, None);
    for (i, ch) in rest.char_indices() {
        if esc { esc = false; continue; }
        if in_d {
            if ch == '\\' { esc = true; } else if ch == '"' { in_d = false; }
            continue;
        }
        if in_s { if ch == '\'' { in_s = false; } continue; }
        match ch {
            '"' => in_d = true,
            '\'' => in_s = true,
            ']' if rest[i..].starts_with(close_pat) => {
                let tail = rest[i + close_pat.len()..].trim();
                if tail.is_empty() || tail.starts_with('#') { end_idx = Some(i); }
                break;
            }
            _ => {}
        }
    }
    let inner = rest[..end_idx?].trim();
    if inner.is_empty() { return None; }
    let (mut segs, mut cur, mut qd, mut qs, mut qesc) = (Vec::new(), String::new(), false, false, false);
    for ch in inner.chars() {
        if qesc { cur.push(ch); qesc = false; continue; }
        if qd {
            if ch == '\\' { qesc = true; } else if ch == '"' { qd = false; } else { cur.push(ch); }
            continue;
        }
        if qs { if ch == '\'' { qs = false; } else { cur.push(ch); } continue; }
        match ch {
            '"' => qd = true,
            '\'' => qs = true,
            '.' => { segs.push(cur.trim().to_string()); cur.clear(); }
            _ => cur.push(ch),
        }
    }
    segs.push(cur.trim().to_string());
    Some(segs)
}

fn collapse_blank_lines(lines: &[String]) -> String {
    let mut out = String::new();
    let mut prev_blank = false;
    for line in lines {
        let is_blank = line.trim().is_empty();
        if is_blank && prev_blank {
            continue;
        }
        out.push_str(line);
        out.push('\n');
        prev_blank = is_blank;
    }
    while out.ends_with("\n\n") {
        out.pop();
    }
    out
}

/// Strip `[islands.<island_id>]` and ALL nested `[islands.<island_id>.*]` / `[[islands.<island_id>.*]]`
/// subtables from a cluster TOML document without touching other islands (e.g. `worker_10`).
pub fn strip_island_sections(toml_src: &str, island_id: &str) -> String {
    let mut kept_lines: Vec<String> = Vec::new();
    let mut skipping = false;
    for line in toml_src.lines() {
        if let Some(segs) = parse_toml_table_header_segments(line) {
            skipping = segs.len() >= 2 && segs[0] == "islands" && segs[1] == island_id;
        }
        if !skipping {
            kept_lines.push(line.to_string());
        }
    }
    collapse_blank_lines(&kept_lines)
}

/// Atomically replace `[islands.<island_id>]` and `[islands.<island_id>.units]` in-place
/// (preserving `[islands.<island_id>.tune]` and all other
/// sections), or append `replacement` cleanly if `[islands.<island_id>]` did not yet exist.
pub(crate) fn replace_island_base_sections(
    toml_src: &str,
    island_id: &str,
    replacement: &str,
) -> String {
    let mut out_lines: Vec<String> = Vec::new();
    let mut skipping = false;
    let mut inserted = false;
    let rep_lines: Vec<String> = replacement.trim().lines().map(str::to_string).collect();

    for line in toml_src.lines() {
        if let Some(segs) = parse_toml_table_header_segments(line) {
            let is_base_or_units = segs.first().map(String::as_str) == Some("islands")
                && segs.get(1).map(String::as_str) == Some(island_id)
                && (segs.len() == 2
                    || (segs.len() == 3 && segs.get(2).map(String::as_str) == Some("units")));
            if is_base_or_units {
                if !inserted {
                    if out_lines.last().is_some_and(|l| !l.trim().is_empty()) {
                        out_lines.push(String::new());
                    }
                    out_lines.extend(rep_lines.iter().cloned());
                    out_lines.push(String::new());
                    inserted = true;
                }
                skipping = true;
                continue;
            }
            skipping = false;
        }
        if !skipping {
            out_lines.push(line.to_string());
        }
    }

    if !inserted {
        if out_lines.last().is_some_and(|l| !l.trim().is_empty()) {
            out_lines.push(String::new());
        }
        out_lines.extend(rep_lines);
    }
    collapse_blank_lines(&out_lines)
}

fn strip_toml_line_comment(line: &str) -> &str {
    let (bytes, mut i, mut in_d, mut in_s) = (line.as_bytes(), 0usize, false, false);
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if in_d => { i += 2; continue; }
            b'"' if !in_s => in_d = !in_d,
            b'\'' if !in_d => in_s = !in_s,
            b'#' if !in_d && !in_s => return &line[..i],
            _ => {}
        }
        i += 1;
    }
    line
}

fn is_islands_assignment_line(line: &str) -> Option<(String, usize)> {
    let code = strip_toml_line_comment(line);
    let indent_len = code.len() - code.trim_start().len();
    let after_key = code[indent_len..].strip_prefix("islands")?;
    let next = after_key.chars().next()?;
    if !next.is_whitespace() && next != '=' { return None; }
    let eq_rel = after_key.find('=')?;
    if !after_key[..eq_rel].trim().is_empty() { return None; }
    Some((line[..indent_len].to_string(), indent_len + "islands".len() + eq_rel + 1))
}

fn parse_string_array_items(raw_inner: &str) -> Option<Vec<String>> {
    let (mut items, bytes, mut i) = (Vec::new(), raw_inner.as_bytes(), 0usize);
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') { i += 1; }
        if i >= bytes.len() { break; }
        match bytes[i] {
            b'"' => {
                i += 1;
                let (mut val, mut closed) = (String::new(), false);
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() { val.push(bytes[i + 1] as char); i += 2; continue; }
                    if bytes[i] == b'"' { i += 1; closed = true; break; }
                    let ch = raw_inner[i..].chars().next()?;
                    val.push(ch);
                    i += ch.len_utf8();
                }
                if !closed { return None; }
                items.push(val);
            }
            b'\'' => {
                i += 1;
                let start = i;
                while i < bytes.len() && bytes[i] != b'\'' { i += 1; }
                if i >= bytes.len() { return None; }
                items.push(raw_inner[start..i].to_string());
                i += 1;
            }
            _ => return None,
        }
    }
    Some(items)
}

/// Remove `island_id` from every `[groups.<name>].islands` array in a cluster TOML document
/// without altering unrelated group entries, comments, or sibling island IDs (e.g. `worker_10`).
pub fn strip_island_from_group_arrays(toml_src: &str, island_id: &str) -> String {
    let lines: Vec<&str> = toml_src.lines().collect();
    let (mut out, mut in_group, mut i) = (Vec::with_capacity(lines.len()), false, 0usize);
    while i < lines.len() {
        let line = lines[i];
        if let Some(segs) = parse_toml_table_header_segments(line) {
            in_group = segs.len() == 2 && segs[0] == "groups";
            out.push(line.to_string());
            i += 1;
            continue;
        }
        let Some((indent, val_start)) = in_group.then(|| is_islands_assignment_line(line)).flatten() else {
            out.push(line.to_string());
            i += 1;
            continue;
        };
        let Some(open_rel) = strip_toml_line_comment(&line[val_start..]).find('[') else {
            out.push(line.to_string());
            i += 1;
            continue;
        };
        let (mut inner, mut end_idx, mut depth, mut trailing, mut found) =
            (String::new(), i, 0i32, String::new(), false);
        let (mut scan, mut col) = (i, val_start + open_rel);
        'scan: while scan < lines.len() {
            let raw_l = lines[scan];
            let code_l = strip_toml_line_comment(raw_l);
            let slice = if col <= code_l.len() { &code_l[col..] } else { "" };
            let (bytes, mut j, mut in_d, mut in_s) = (slice.as_bytes(), 0usize, false, false);
            while j < bytes.len() {
                match bytes[j] {
                    b'\\' if in_d => {
                        inner.push('\\');
                        if j + 1 < bytes.len() { inner.push(bytes[j + 1] as char); j += 2; } else { j += 1; }
                        continue;
                    }
                    b'"' if !in_s => { in_d = !in_d; inner.push('"'); }
                    b'\'' if !in_d => { in_s = !in_s; inner.push('\''); }
                    b'[' if !in_d && !in_s => { depth += 1; if depth > 1 { inner.push('['); } }
                    b']' if !in_d && !in_s => {
                        depth -= 1;
                        if depth == 0 {
                            let tail = raw_l[col + j + 1..].trim();
                            if !tail.is_empty() { trailing = format!(" {tail}"); }
                            end_idx = scan;
                            found = true;
                            break 'scan;
                        }
                        inner.push(']');
                    }
                    _ => {
                        let ch = slice[j..].chars().next().unwrap_or(' ');
                        inner.push(ch);
                        j += ch.len_utf8();
                        continue;
                    }
                }
                j += 1;
            }
            inner.push(' ');
            scan += 1;
            col = 0;
        }
        if found && let Some(items) = parse_string_array_items(&inner) && items.iter().any(|x| x == island_id) {
            let kept: Vec<String> = items.into_iter().filter(|x| x != island_id).map(|x| format!("{x:?}")).collect();
            out.push(format!("{indent}islands = [{}]{trailing}", kept.join(", ")));
        } else {
            out.extend(lines[i..=end_idx].iter().map(|s| (*s).to_string()));
        }
        i = end_idx + 1;
    }
    let mut rendered = out.join("\n");
    if toml_src.ends_with('\n') || !rendered.is_empty() { rendered.push('\n'); }
    rendered
}
