//! Low-level TOML subset lexer and recursive value parser.
//!
//! Inputs: single-line or delimiter-accumulated TOML key/value slices and line numbers.
//! Outputs: parsed keys, [`TomlVal`] trees (strings, booleans, integers, floats, arrays,
//! inline tables), and comment/delimiter scanning helpers.
//! Invariants: caps nesting depth at `MAX_TOML_DEPTH` (32), rejects non-finite floats,
//! duplicate inline-table keys, trailing inline-table commas, and unescaped control chars.

use crate::schema::is_valid_ident;
use anyhow::{Context, bail, ensure};
use std::collections::BTreeMap;

const MAX_TOML_DEPTH: usize = 32;

#[derive(Clone, Debug, PartialEq)]
pub(super) enum TomlVal {
    Str(String),
    Bool(bool),
    Int(i64),
    Float(f64),
    Array(Vec<TomlVal>),
    InlineTable(BTreeMap<String, TomlVal>),
}

pub(super) fn parse_key(raw: &str, line_no: usize) -> anyhow::Result<String> {
    ensure!(!raw.is_empty(), "line {line_no}: empty key");
    if raw.starts_with('"') || raw.starts_with('\'') {
        let (s, rest) = parse_string_token(raw, line_no)?;
        ensure!(
            rest.trim().is_empty(),
            "line {line_no}: trailing characters after quoted key"
        );
        ensure!(!s.is_empty(), "line {line_no}: empty quoted key");
        return Ok(s);
    }
    ensure!(is_valid_ident(raw), "line {line_no}: invalid bare key {raw:?}");
    Ok(raw.to_string())
}

pub(super) fn parse_value(raw: &str, line_no: usize) -> anyhow::Result<TomlVal> {
    let s = raw.trim();
    ensure!(!s.is_empty(), "line {line_no}: missing value");
    let (val, rest) = parse_value_prefix(s, line_no, 0)?;
    ensure!(
        rest.trim().is_empty(),
        "line {line_no}: unexpected trailing token {:?}",
        rest.trim()
    );
    Ok(val)
}

fn parse_value_prefix(s: &str, line_no: usize, depth: usize) -> anyhow::Result<(TomlVal, &str)> {
    ensure!(
        depth <= MAX_TOML_DEPTH,
        "line {line_no}: TOML nesting depth exceeded limit ({MAX_TOML_DEPTH})"
    );
    let s = s.trim_start();
    ensure!(!s.is_empty(), "line {line_no}: expected value");
    let first = s.as_bytes()[0];
    match first {
        b'"' | b'\'' => {
            let (text, rest) = parse_string_token(s, line_no)?;
            Ok((TomlVal::Str(text), rest))
        }
        b'{' => parse_inline_table(s, line_no, depth + 1),
        b'[' => parse_array(s, line_no, depth + 1),
        _ => {
            let end = s
                .find(|c: char| matches!(c, ',' | '}' | ']' | ' ' | '\t'))
                .unwrap_or(s.len());
            let tok = &s[..end];
            let rest = &s[end..];
            if tok == "true" {
                return Ok((TomlVal::Bool(true), rest));
            }
            if tok == "false" {
                return Ok((TomlVal::Bool(false), rest));
            }
            let clean = tok.replace('_', "");
            if let Ok(n) = clean.parse::<i64>() {
                return Ok((TomlVal::Int(n), rest));
            }
            if let Ok(f) = clean.parse::<f64>() {
                ensure!(
                    f.is_finite(),
                    "line {line_no}: non-finite float literal {tok:?} is not allowed"
                );
                return Ok((TomlVal::Float(f), rest));
            }
            bail!("line {line_no}: invalid TOML value token {tok:?}");
        }
    }
}

fn parse_inline_table(s: &str, line_no: usize, depth: usize) -> anyhow::Result<(TomlVal, &str)> {
    ensure!(
        depth <= MAX_TOML_DEPTH,
        "line {line_no}: TOML nesting depth exceeded limit ({MAX_TOML_DEPTH})"
    );
    let mut rest = s[1..].trim_start();
    let mut map = BTreeMap::new();
    if let Some(after) = rest.strip_prefix('}') {
        return Ok((TomlVal::InlineTable(map), after));
    }
    loop {
        let eq_pos = find_unquoted_byte(rest, b'=')
            .with_context(|| format!("line {line_no}: expected `key = value` inside inline table"))?;
        let key = parse_key(rest[..eq_pos].trim(), line_no)?;
        let after_eq = rest[eq_pos + 1..].trim_start();
        let (val, next) = parse_value_prefix(after_eq, line_no, depth)?;
        ensure!(
            map.insert(key.clone(), val).is_none(),
            "line {line_no}: duplicate key {key:?} in inline table"
        );
        rest = next.trim_start();
        if let Some(after) = rest.strip_prefix(',') {
            rest = after.trim_start();
            ensure!(
                !rest.starts_with('}'),
                "line {line_no}: trailing comma not allowed in TOML inline table"
            );
        } else if let Some(after) = rest.strip_prefix('}') {
            return Ok((TomlVal::InlineTable(map), after));
        } else {
            bail!("line {line_no}: expected ',' or '}}' in inline table near {rest:?}");
        }
    }
}

fn parse_array(s: &str, line_no: usize, depth: usize) -> anyhow::Result<(TomlVal, &str)> {
    ensure!(
        depth <= MAX_TOML_DEPTH,
        "line {line_no}: TOML nesting depth exceeded limit ({MAX_TOML_DEPTH})"
    );
    let mut rest = s[1..].trim_start();
    let mut items = Vec::new();
    if let Some(after) = rest.strip_prefix(']') {
        return Ok((TomlVal::Array(items), after));
    }
    loop {
        let (val, next) = parse_value_prefix(rest, line_no, depth)?;
        items.push(val);
        rest = next.trim_start();
        if let Some(after) = rest.strip_prefix(',') {
            rest = after.trim_start();
            if let Some(end_after) = rest.strip_prefix(']') {
                return Ok((TomlVal::Array(items), end_after));
            }
        } else if let Some(after) = rest.strip_prefix(']') {
            return Ok((TomlVal::Array(items), after));
        } else {
            bail!("line {line_no}: expected ',' or ']' in array near {rest:?}");
        }
    }
}

fn parse_string_token(s: &str, line_no: usize) -> anyhow::Result<(String, &str)> {
    if let Some(body) = s.strip_prefix('\'') {
        let end = body
            .find('\'')
            .with_context(|| format!("line {line_no}: unterminated single-quoted string"))?;
        return Ok((body[..end].to_string(), &body[end + 1..]));
    }
    let body = s
        .strip_prefix('"')
        .with_context(|| format!("line {line_no}: expected string literal"))?;
    let mut out = String::new();
    let mut chars = body.char_indices();
    while let Some((idx, ch)) = chars.next() {
        match ch {
            '"' => return Ok((out, &body[idx + 1..])),
            '\\' => {
                let (_, esc) = chars
                    .next()
                    .with_context(|| format!("line {line_no}: unterminated escape sequence"))?;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000C}'),
                    'u' | 'U' => {
                        let digits = if esc == 'u' { 4 } else { 8 };
                        let mut hex = String::with_capacity(digits);
                        for _ in 0..digits {
                            let (_, d) = chars.next().with_context(|| {
                                format!("line {line_no}: truncated unicode escape")
                            })?;
                            hex.push(d);
                        }
                        let code = u32::from_str_radix(&hex, 16)
                            .with_context(|| format!("line {line_no}: invalid hex \\{esc}{hex}"))?;
                        let decoded = char::from_u32(code).with_context(|| {
                            format!("line {line_no}: invalid unicode scalar U+{hex}")
                        })?;
                        out.push(decoded);
                    }
                    other => bail!("line {line_no}: unknown string escape '\\{other}'"),
                }
            }
            c if c.is_control() && c != '\t' => {
                bail!("line {line_no}: unescaped control character in string")
            }
            c => out.push(c),
        }
    }
    bail!("line {line_no}: unterminated double-quoted string");
}

pub(super) fn strip_comment(line: &str) -> anyhow::Result<&str> {
    let bytes = line.as_bytes();
    let mut i = 0;
    let mut in_double = false;
    let mut in_single = false;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if in_double => {
                i += 2;
                continue;
            }
            b'"' if !in_single => in_double = !in_double,
            b'\'' if !in_double => in_single = !in_single,
            b'#' if !in_double && !in_single => return Ok(&line[..i]),
            _ => {}
        }
        i += 1;
    }
    Ok(line)
}

pub(super) fn has_unclosed_delimiters(s: &str) -> anyhow::Result<bool> {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut in_double = false;
    let mut in_single = false;
    let mut braces = 0i32;
    let mut brackets = 0i32;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if in_double => {
                i += 2;
                continue;
            }
            b'"' if !in_single => in_double = !in_double,
            b'\'' if !in_double => in_single = !in_single,
            b'{' if !in_double && !in_single => {
                braces += 1;
                ensure!(
                    (braces + brackets) as usize <= MAX_TOML_DEPTH,
                    "TOML nesting depth exceeded limit ({MAX_TOML_DEPTH})"
                );
            }
            b'}' if !in_double && !in_single => braces -= 1,
            b'[' if !in_double && !in_single => {
                brackets += 1;
                ensure!(
                    (braces + brackets) as usize <= MAX_TOML_DEPTH,
                    "TOML nesting depth exceeded limit ({MAX_TOML_DEPTH})"
                );
            }
            b']' if !in_double && !in_single => brackets -= 1,
            _ => {}
        }
        i += 1;
    }
    ensure!(braces >= 0 && brackets >= 0, "unmatched closing delimiter in {s:?}");
    Ok(braces > 0 || brackets > 0)
}

pub(super) fn split_key_value(line: &str) -> Option<(&str, &str)> {
    let pos = find_unquoted_byte(line, b'=')?;
    Some((&line[..pos], &line[pos + 1..]))
}

fn find_unquoted_byte(s: &str, target: u8) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut in_double = false;
    let mut in_single = false;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if in_double => {
                i += 2;
                continue;
            }
            b'"' if !in_single => in_double = !in_double,
            b'\'' if !in_double => in_single = !in_single,
            b if b == target && !in_double && !in_single => return Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}
