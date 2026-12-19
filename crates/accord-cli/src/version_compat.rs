//! Shared local protocol/CLI version constants and strict `major.minor` parser.
//!
//! Role: single source of truth for `LOCAL_ACRD_PROTOCOL`, `LOCAL_CLI_VERSION`, and
//! `parse_major_minor` across `status_cmd` and `up_cluster_filter`.
//! Inputs: raw protocol version strings reported by local metadata or remote `Probe` RPCs.
//! Outputs: normalized `(major, minor)` tuples for fail-closed 2-tier compatibility checks.
//! Invariants: requires at least two numeric dot-separated components (`major.minor[.patch]`)
//! so malformed single-component values such as `"1"` or `"0"` are rejected uniformly.

/// Current local `ACRD` wire protocol version string (`major.minor.patch`), decoupled from
/// `CARGO_PKG_VERSION` so CLI version bumps do not falsely flag protocol-compatible peers.
pub const LOCAL_ACRD_PROTOCOL: &str = "0.6.0";

/// Current local `accord` CLI package version string (`Cargo.toml` workspace version).
pub const LOCAL_CLI_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Parse a `major.minor[.patch]` version string (optional `acrd-`/`acrd_` and/or `v` prefix,
/// optional `-pre`/`+build` suffix) into `(major, minor)`.
///
/// Strictly requires both `major` and `minor` numeric components; single-component strings
/// such as `"1"` or `"0"` return `None`.
pub fn parse_major_minor(raw: &str) -> Option<(u32, u32)> {
    let trimmed = raw.trim();
    let without_acrd = if trimmed.len() >= 5
        && (trimmed.as_bytes()[..5].eq_ignore_ascii_case(b"acrd-")
            || trimmed.as_bytes()[..5].eq_ignore_ascii_case(b"acrd_"))
    {
        &trimmed[5..]
    } else {
        trimmed
    };
    let stripped = without_acrd
        .strip_prefix('v')
        .or_else(|| without_acrd.strip_prefix('V'))
        .unwrap_or(without_acrd);
    if stripped.is_empty() {
        return None;
    }

    let core = stripped.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major_str = parts.next()?;
    let minor_str = parts.next()?;
    let patch_opt = parts.next();
    if parts.next().is_some() {
        return None;
    }

    let major = parse_ascii_u32(major_str)?;
    let minor = parse_ascii_u32(minor_str)?;
    if let Some(patch_str) = patch_opt {
        let _ = parse_ascii_u32(patch_str)?;
    }

    Some((major, minor))
}

fn parse_ascii_u32(part: &str) -> Option<u32> {
    if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    part.parse::<u32>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_major_minor_handles_valid_semver_and_prefixes() {
        assert_eq!(parse_major_minor("0.6.0"), Some((0, 6)));
        assert_eq!(parse_major_minor("0.6"), Some((0, 6)));
        assert_eq!(parse_major_minor(" 0.6.2 "), Some((0, 6)));
        assert_eq!(parse_major_minor("v0.6.2"), Some((0, 6)));
        assert_eq!(parse_major_minor("V1.2"), Some((1, 2)));
        assert_eq!(parse_major_minor("acrd-0.6"), Some((0, 6)));
        assert_eq!(parse_major_minor("acrd-0.6.0"), Some((0, 6)));
        assert_eq!(parse_major_minor("ACRD_0.6.1"), Some((0, 6)));
        assert_eq!(parse_major_minor("acrd-v0.6.0"), Some((0, 6)));
        assert_eq!(parse_major_minor("0.6.0-rc1+build42"), Some((0, 6)));
        assert_eq!(parse_major_minor("1.0-dev"), Some((1, 0)));
    }

    #[test]
    fn parse_major_minor_rejects_single_component_and_invalid_strings() {
        for bad in [
            "1",
            "0",
            "v1",
            "acrd-1",
            "",
            "   ",
            "v",
            "acrd-",
            "acrd_",
            "not-a-version",
            "0.",
            ".6",
            "0.6.",
            "0.6.x",
            "0.6.0.1",
            "0.6abc",
            "0.-1",
            "-0.6",
            "1..2",
        ] {
            assert_eq!(
                parse_major_minor(bad),
                None,
                "expected {bad:?} to be rejected as malformed"
            );
        }
    }
}
