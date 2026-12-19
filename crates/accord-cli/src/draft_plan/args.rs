//! Drafter CLI policy parsing and raw `engine_args` inspection helpers for `accord up`.
//!
//! Inputs: CLI `--drafter` / `--no-draft` flags and merged raw `engine_args` token slices.
//! Outputs: normalized [`RequestedDrafterMode`] plus engine-neutral detection of explicit
//! `--mtp <path>` / `--mtp=<path>` external MTP packs and `--drafter` / `--no-draft` overrides.

use accord_gguf::paths_alias;
use anyhow::{Result, bail};
use std::fs;
use std::path::{Path, PathBuf};

/// User-requested speculative drafting policy on `accord up`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RequestedDrafterMode {
    /// Default: use explicit/configured draft GGUF or auto-discover `*dflash*.gguf`;
    /// otherwise let the engine apply its own native default.
    Auto,
    /// Require DFlash / DFlash2 companion block-diffusion drafter.
    DFlash2,
    /// Require Multi-Token Prediction (`MTP`) — from `--draft-model`, an external `--mtp` pack in
    /// `engine_args`, embedded `blk.<N>.nextn.*` tensors, or auto-discovered `*mtp*.gguf`.
    Mtp,
    /// Explicitly disable all speculative drafting across every stage (`--no-draft` / `--drafter none`).
    None,
}

impl RequestedDrafterMode {
    pub(crate) fn parse(drafter_flag: Option<&str>, no_draft: bool) -> Result<Self> {
        let from_flag = match drafter_flag.map(str::trim).filter(|s| !s.is_empty()) {
            None => None,
            Some(s) if s.eq_ignore_ascii_case("auto") => Some(Self::Auto),
            Some(s) if s.eq_ignore_ascii_case("dflash2") || s.eq_ignore_ascii_case("dflash") => {
                Some(Self::DFlash2)
            }
            Some(s) if s.eq_ignore_ascii_case("mtp") || s.eq_ignore_ascii_case("nextn") => {
                Some(Self::Mtp)
            }
            Some(s) if s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("off") => {
                Some(Self::None)
            }
            Some(other) => bail!(
                "unsupported --drafter value {other:?} (expected auto, dflash2, mtp, or none)"
            ),
        };
        if no_draft {
            if let Some(mode @ (Self::DFlash2 | Self::Mtp)) = from_flag {
                bail!(
                    "cannot combine --no-draft with --drafter {}",
                    match mode {
                        Self::DFlash2 => "dflash2",
                        Self::Mtp => "mtp",
                        _ => unreachable!(),
                    }
                );
            }
            return Ok(Self::None);
        }
        Ok(from_flag.unwrap_or(Self::Auto))
    }
}

/// Returns `true` when raw `engine_args` supplies an external MTP pack via `--mtp <path>`
/// or `--mtp=<path>`.
pub(crate) fn engine_args_has_external_mtp(engine_args: &[String]) -> bool {
    let mut i = 0;
    while i < engine_args.len() {
        let tok = engine_args[i].trim();
        if tok == "--mtp" {
            if let Some(val) = engine_args.get(i + 1).map(|s| s.trim())
                && !val.is_empty()
                && !val.starts_with('-')
            {
                return true;
            }
        } else if let Some(val) = tok.strip_prefix("--mtp=")
            && !val.trim().is_empty()
        {
            return true;
        }
        i += 1;
    }
    false
}

/// Inspect raw `engine_args` (in precedence order) for an explicit `--drafter <mode>`,
/// `--drafter=<mode>`, or `--no-draft` override. Last recognized flag wins.
pub(crate) fn engine_args_drafter_override(engine_args: &[String]) -> Option<RequestedDrafterMode> {
    let mut found = None;
    let mut i = 0;
    while i < engine_args.len() {
        let tok = engine_args[i].trim();
        if tok == "--no-draft" {
            found = Some(RequestedDrafterMode::None);
        } else if tok == "--drafter" {
            if let Some(val) = engine_args.get(i + 1)
                && let Ok(mode) = RequestedDrafterMode::parse(Some(val), false)
            {
                found = Some(mode);
                i += 2;
                continue;
            }
        } else if let Some(val) = tok.strip_prefix("--drafter=")
            && let Ok(mode) = RequestedDrafterMode::parse(Some(val), false)
        {
            found = Some(mode);
        }
        i += 1;
    }
    found
}

/// Discover a single companion `*<keyword>*.gguf` file adjacent to `model_path` (excluding the
/// model itself, `.part.` files, and `slice_*` files). Fails closed if multiple matches exist.
pub(super) fn discover_single_companion_by_keyword(
    model_path: &Path,
    keyword: &str,
    mode_hint: &str,
) -> Result<Option<PathBuf>> {
    let parent = model_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut matches = Vec::new();
    if let Ok(rd) = fs::read_dir(parent) {
        for entry in rd.flatten() {
            let p = entry.path();
            if !p.is_file() || paths_alias(&p, model_path).unwrap_or(false) {
                continue;
            }
            let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let lower = fname.to_ascii_lowercase();
            if lower.ends_with(".gguf")
                && lower.contains(keyword)
                && !lower.contains(".part.")
                && !lower.starts_with("slice_")
            {
                matches.push(p);
            }
        }
    }
    matches.sort();
    match matches.len() {
        0 => Ok(None),
        1 => {
            println!(
                "Auto-discovered companion draft model {} ...",
                matches[0].display()
            );
            Ok(Some(matches.remove(0)))
        }
        _ => bail!(
            "multiple companion *{keyword}*.gguf files found in {}; specify --draft-model <PATH> or {mode_hint}",
            parent.display()
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_string()).collect()
    }

    #[test]
    fn engine_args_detects_external_mtp_flags_without_false_positives() {
        assert!(!engine_args_has_external_mtp(&[]));
        assert!(!engine_args_has_external_mtp(&s(&["--mtp"])));
        assert!(!engine_args_has_external_mtp(&s(&["--mtp", ""])));
        assert!(!engine_args_has_external_mtp(&s(&["--mtp", "--verbose"])));
        assert!(!engine_args_has_external_mtp(&s(&["--mtp="])));
        assert!(!engine_args_has_external_mtp(&s(&["--mtp-steps", "4"])));
        assert!(engine_args_has_external_mtp(&s(&["--mtp", "/opt/mtp_rt"])));
        assert!(engine_args_has_external_mtp(&s(&[
            "--verbose",
            "--mtp=/opt/mtp_rt"
        ])));
    }

    #[test]
    fn engine_args_drafter_override_uses_last_wins_and_handles_no_draft() {
        assert_eq!(engine_args_drafter_override(&[]), None);
        assert_eq!(
            engine_args_drafter_override(&s(&["--drafter", "mtp"])),
            Some(RequestedDrafterMode::Mtp)
        );
        assert_eq!(
            engine_args_drafter_override(&s(&["--drafter=MTP"])),
            Some(RequestedDrafterMode::Mtp)
        );
        assert_eq!(
            engine_args_drafter_override(&s(&["--drafter", "none"])),
            Some(RequestedDrafterMode::None)
        );
        assert_eq!(
            engine_args_drafter_override(&s(&["--no-draft"])),
            Some(RequestedDrafterMode::None)
        );
        assert_eq!(
            engine_args_drafter_override(&s(&[
                "--drafter",
                "mtp",
                "--drafter=dflash2"
            ])),
            Some(RequestedDrafterMode::DFlash2)
        );
        assert_eq!(
            engine_args_drafter_override(&s(&["--drafter", "unknown"])),
            None
        );
    }
}
