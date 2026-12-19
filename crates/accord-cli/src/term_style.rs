//! Lightweight, zero-dependency ANSI terminal styling and 80–100 column layout helpers.
//!
//! Role: provides restrained semantic colors and width-aware padding/wrapping for human CLI
//! tables (`accord status`, `accord plugin ls`, `accord model plan`, `accord up`).
//! Inputs: TTY detection (`std::io::IsTerminal`), `NO_COLOR` / `CLICOLOR` / `TERM` environment
//! variables, and `--json` mode flags.
//! Outputs: plain or ANSI-styled strings whose alignment is computed strictly from visible widths.
//! Invariants: emits zero `\x1b` escape sequences whenever `--json` is active, stdout is not a
//! terminal, `NO_COLOR` is non-empty, `CLICOLOR=0`, or `TERM=dumb`.

use std::io::IsTerminal;

/// Pure color-policy predicate for deterministic testing without mutating process env vars.
pub(crate) fn should_use_color(
    is_tty: bool,
    no_color: Option<&str>,
    cli_color: Option<&str>,
    term: Option<&str>,
) -> bool {
    if !is_tty {
        return false;
    }
    if no_color.is_some_and(|v| !v.is_empty()) {
        return false;
    }
    if cli_color.is_some_and(|v| v.trim() == "0") {
        return false;
    }
    if term.is_some_and(|t| t.trim().eq_ignore_ascii_case("dumb")) {
        return false;
    }
    true
}

/// Return `true` when stdout is an interactive terminal and color output is not disabled.
pub fn stdout_supports_color() -> bool {
    let no_color = std::env::var("NO_COLOR").ok();
    let cli_color = std::env::var("CLICOLOR").ok();
    let term = std::env::var("TERM").ok();
    should_use_color(
        std::io::stdout().is_terminal(),
        no_color.as_deref(),
        cli_color.as_deref(),
        term.as_deref(),
    )
}

/// Restrained ANSI palette wrapper that becomes a no-op when `enabled == false`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Style {
    enabled: bool,
}

impl Style {
    #[cfg(test)]
    pub const fn plain() -> Self {
        Self { enabled: false }
    }

    #[cfg(test)]
    pub const fn colored() -> Self {
        Self { enabled: true }
    }

    pub fn for_stdout(json: bool) -> Self {
        Self {
            enabled: !json && stdout_supports_color(),
        }
    }

    fn paint(self, code: &str, text: &str) -> String {
        if self.enabled && !text.is_empty() {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }

    pub fn bold(self, text: &str) -> String {
        self.paint("1", text)
    }

    pub fn dim(self, text: &str) -> String {
        self.paint("2", text)
    }

    pub fn green(self, text: &str) -> String {
        self.paint("32", text)
    }

    pub fn yellow(self, text: &str) -> String {
        self.paint("33", text)
    }

    pub fn red(self, text: &str) -> String {
        self.paint("31", text)
    }

    pub fn cyan(self, text: &str) -> String {
        self.paint("36", text)
    }
}

/// Right-pad `styled` using the visible character count of `plain` so ANSI escapes never skew columns.
pub fn pad_right_visible(plain: &str, width: usize, styled: &str) -> String {
    let vis = plain.chars().count();
    if vis >= width {
        styled.to_string()
    } else {
        format!("{styled}{}", " ".repeat(width - vis))
    }
}

/// Left-pad `styled` using the visible character count of `plain`.
pub fn pad_left_visible(plain: &str, width: usize, styled: &str) -> String {
    let vis = plain.chars().count();
    if vis >= width {
        styled.to_string()
    } else {
        format!("{}{styled}", " ".repeat(width - vis))
    }
}

/// Truncate a plain label with an ASCII ellipsis (`...`) if it exceeds `max_chars`.
pub fn truncate_ellipsis(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    if max_chars <= 3 {
        return text.chars().take(max_chars).collect();
    }
    let kept: String = text.chars().take(max_chars - 3).collect();
    format!("{kept}...")
}

/// Wrap comma-separated items across 1 or more lines within `max_width` columns,
/// keeping a trailing comma on each non-final wrapped line.
pub fn wrap_csv_lines(
    items: &[String],
    first_prefix: &str,
    cont_prefix: &str,
    max_width: usize,
) -> Vec<String> {
    if items.is_empty() {
        return vec![format!("{first_prefix}(none)")];
    }
    let mut lines = Vec::new();
    let mut cur = first_prefix.to_string();
    let mut cur_has_item = false;
    let last_idx = items.len() - 1;
    for (idx, item) in items.iter().enumerate() {
        let sep = if cur_has_item { ", " } else { "" };
        let trailing_comma = usize::from(idx < last_idx);
        let projected = cur.chars().count() + sep.len() + item.chars().count() + trailing_comma;
        if cur_has_item && projected > max_width {
            cur.push(',');
            lines.push(cur);
            cur = format!("{cont_prefix}{item}");
            cur_has_item = true;
        } else {
            cur.push_str(sep);
            cur.push_str(item);
            cur_has_item = true;
        }
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_policy_respects_tty_no_color_clicolor_and_dumb_term() {
        assert!(should_use_color(true, None, None, Some("xterm-256color")));
        assert!(should_use_color(true, Some(""), None, None));
        assert!(!should_use_color(false, None, None, Some("xterm-256color")));
        assert!(!should_use_color(true, Some("1"), None, Some("xterm-256color")));
        assert!(!should_use_color(true, Some("true"), None, None));
        assert!(!should_use_color(true, None, Some("0"), Some("xterm-256color")));
        assert!(!should_use_color(true, None, None, Some("dumb")));
        assert!(!should_use_color(true, None, None, Some("DUMB")));
        assert!(!Style::for_stdout(true).enabled);
    }

    #[test]
    fn plain_style_emits_zero_ansi_and_colored_preserves_visible_padding() {
        let plain = Style::plain();
        for rendered in [
            plain.bold("Header"),
            plain.dim("meta"),
            plain.green("ONLINE"),
            plain.yellow("[WARN]"),
            plain.red("OFFLINE"),
            plain.cyan("[local]"),
        ] {
            assert!(!rendered.contains('\x1b'), "unexpected ANSI escape: {rendered:?}");
        }

        let colored = Style::colored();
        let g = colored.green("ONLINE");
        assert!(g.starts_with("\x1b[32m") && g.ends_with("\x1b[0m"));
        let padded = pad_right_visible("ONLINE", 10, &g);
        assert_eq!(padded, format!("{g}    "));
        let left_padded = pad_left_visible("1.2ms", 8, &colored.dim("1.2ms"));
        assert_eq!(left_padded, format!("   {}", colored.dim("1.2ms")));
    }

    #[test]
    fn wrap_csv_and_truncate_keep_lines_bounded() {
        let items: Vec<String> = (0..10).map(|i| format!("arch_name_{i}")).collect();
        let lines = wrap_csv_lines(&items, "      archs    : ", "                 ", 60);
        assert!(lines.len() >= 2);
        for (idx, line) in lines.iter().enumerate() {
            assert!(line.chars().count() <= 60, "line too wide ({}): {line}", line.len());
            if idx + 1 < lines.len() {
                assert!(
                    line.ends_with(','),
                    "non-final wrapped CSV line should end with comma: {line:?}"
                );
            } else {
                assert!(
                    !line.ends_with(','),
                    "final wrapped CSV line should not end with comma: {line:?}"
                );
            }
        }
        let rejoined: String = lines
            .iter()
            .enumerate()
            .map(|(i, l)| {
                if i == 0 {
                    l.trim_start_matches("      archs    : ")
                } else {
                    l.trim_start()
                }
            })
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(rejoined, items.join(", "));
        assert_eq!(
            wrap_csv_lines(&["only_one".to_string()], "archs: ", "       ", 60),
            vec!["archs: only_one".to_string()]
        );
        assert_eq!(truncate_ellipsis("short", 10), "short");
        assert_eq!(truncate_ellipsis("very_long_island_identifier", 12), "very_long...");
    }
}
