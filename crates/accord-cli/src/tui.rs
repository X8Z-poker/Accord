//! Zero-dependency numbered interactive menu and prompts (works over SSH, Windows Terminal, and pipes).

use anyhow::{Context, Result, bail};
use std::io::{self, IsTerminal, Write};

/// True when both stdin and stdout are attached to an interactive terminal.
pub fn is_interactive_tty() -> bool {
    io::stdin().is_terminal() && io::stdout().is_terminal()
}

/// Display a numbered menu (`[1] ...`, `[2] ...`) and return the chosen 0-based index.
pub fn prompt_choice(
    title: &str,
    options: &[(&str, &str)],
    default_idx: usize,
) -> Result<usize> {
    if options.is_empty() {
        bail!("prompt_choice called with empty options");
    }
    println!("{title}");
    for (i, (label, desc)) in options.iter().enumerate() {
        let marker = if i == default_idx { "*" } else { " " };
        println!("  {marker}[{}] {:<16} — {}", i + 1, label, desc);
    }
    print!("Select [1-{}] (default {}): ", options.len(), default_idx + 1);
    io::stdout().flush()?;

    let mut line = String::new();
    let n = io::stdin()
        .read_line(&mut line)
        .context("failed to read menu selection")?;
    if n == 0 {
        return Ok(default_idx);
    }
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Ok(default_idx);
    }
    let num: usize = trimmed.parse().with_context(|| {
        format!("invalid selection {trimmed:?}; enter a number from 1 to {}", options.len())
    })?;
    if num == 0 || num > options.len() {
        bail!("selection {num} out of range (1..={})", options.len());
    }
    Ok(num - 1)
}

/// Prompt for a single line of text with an optional default value.
pub fn prompt_line(prompt: &str, default: Option<&str>) -> Result<String> {
    match default {
        Some(d) if !d.is_empty() => print!("{prompt} [{d}]: "),
        _ => print!("{prompt}: "),
    }
    io::stdout().flush()?;
    let mut line = String::new();
    let _ = io::stdin()
        .read_line(&mut line)
        .context("failed to read input line")?;
    let trimmed = line.trim();
    if trimmed.is_empty() {
        Ok(default.unwrap_or("").to_string())
    } else {
        Ok(trimmed.to_string())
    }
}

/// Prompt for a yes/no confirmation (`[Y/n]` or `[y/N]`).
/// On EOF / closed stdin (`n == 0`), always returns `Ok(false)` to prevent unattended approval.
pub fn prompt_confirm(prompt: &str, default_yes: bool) -> Result<bool> {
    let hint = if default_yes { "Y/n" } else { "y/N" };
    print!("{prompt} [{hint}]: ");
    io::stdout().flush()?;
    let mut line = String::new();
    let n = io::stdin()
        .read_line(&mut line)
        .context("failed to read confirmation")?;
    if n == 0 {
        return Ok(false);
    }
    match line.trim().to_ascii_lowercase().as_str() {
        "" => Ok(default_yes),
        "y" | "yes" => Ok(true),
        "n" | "no" => Ok(false),
        other => bail!("invalid confirmation {other:?}; expected y or n"),
    }
}
