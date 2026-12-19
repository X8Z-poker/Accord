//! Resource budget and load-weight expressions for Accord units.
//!
//! - **Inputs**: Human strings such as `"total:90%"`, `"90%"`, `"free:65%"`, `"80GiB"`,
//!   `"-1536MiB"`, `"0"`, or integer byte values in both TOML and JSON.
//! - **Outputs**: Validated [`BudgetSpec`] / [`WeightSpec`] values with exact integer byte
//!   quantity scaling, exact integer floor percentages, and live-free-aware margin resolution.

use anyhow::{Context, bail, ensure};
use serde::{Deserialize, Deserializer, Serialize};
use std::fmt;
use std::str::FromStr;

/// Unified resource budget expression usable on VRAM, RAM, and storage cache units.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(into = "String")]
pub enum BudgetSpec {
    /// Hard byte cap (`"80GiB"`, `"512MiB"`, `0`, or `"0"` to disable).
    Bytes(u64),
    /// Percentage of total physical capacity (`"total:90%"` or `"90%"`).
    TotalPercent(f64),
    /// Percentage of currently free capacity (`"free:65%"`).
    FreePercent(f64),
    /// Margin left free (`"-1536MiB"` -> `min(total - m, live_free - m)`).
    LeaveMargin(u64),
}

impl Default for BudgetSpec {
    fn default() -> Self {
        Self::Bytes(0)
    }
}

impl BudgetSpec {
    /// Resolve this budget against `(total_bytes, live_free_bytes)`.
    ///
    /// - `LeaveMargin(m)` always yields `total.saturating_sub(m).min(live_free.saturating_sub(m))`,
    ///   so if `live_free <= m` the usable budget is `0`.
    /// - Percentages use exact integer floor arithmetic (`29%` of `100` == `29`,
    ///   `50%` of `u64::MAX` == `u64::MAX / 2`).
    /// - When `clamp_to_free` is `true`, `Bytes` and `TotalPercent` are clamped to
    ///   `live_free_bytes.min(total_bytes)`.
    pub fn resolve(self, total_bytes: u64, live_free_bytes: u64, clamp_to_free: bool) -> u64 {
        let eff_free = live_free_bytes.min(total_bytes);
        match self {
            Self::LeaveMargin(margin) => total_bytes
                .saturating_sub(margin)
                .min(live_free_bytes.saturating_sub(margin)),
            Self::FreePercent(pct) => pct_of_u64(eff_free, pct),
            Self::TotalPercent(pct) => {
                let raw = pct_of_u64(total_bytes, pct);
                if clamp_to_free {
                    raw.min(eff_free)
                } else {
                    raw.min(total_bytes)
                }
            }
            Self::Bytes(bytes) => {
                let raw = bytes.min(total_bytes);
                if clamp_to_free {
                    raw.min(eff_free)
                } else {
                    raw
                }
            }
        }
    }

    /// Resolve against live hardware capacity (always bounded by `live_free_bytes`).
    pub fn resolve_live(self, total_bytes: u64, live_free_bytes: u64) -> u64 {
        self.resolve(total_bytes, live_free_bytes, true)
    }

    /// Returns `true` iff this budget expression is guaranteed to resolve to `0` bytes
    /// on every possible hardware capacity.
    pub fn is_guaranteed_zero(self) -> bool {
        match self {
            Self::Bytes(0) => true,
            Self::TotalPercent(p) | Self::FreePercent(p) => p == 0.0,
            _ => false,
        }
    }

    /// Validate that percentage values are finite and in `0.0..=100.0`.
    pub fn validate(self) -> anyhow::Result<()> {
        match self {
            Self::TotalPercent(p) => {
                ensure!(
                    p.is_finite() && (0.0..=100.0).contains(&p),
                    "total percentage must be finite and within 0..=100, got {p}"
                );
            }
            Self::FreePercent(p) => {
                ensure!(
                    p.is_finite() && (0.0..=100.0).contains(&p),
                    "free percentage must be finite and within 0..=100, got {p}"
                );
            }
            Self::Bytes(_) | Self::LeaveMargin(_) => {}
        }
        Ok(())
    }

    /// Construct a [`BudgetSpec`] from a signed integer byte literal (shared by TOML & JSON).
    pub fn from_signed_int(n: i64) -> Self {
        if n >= 0 {
            Self::Bytes(n as u64)
        } else {
            Self::LeaveMargin(n.unsigned_abs())
        }
    }
}

/// Exact integer floor of `base * (pct / 100)` using decimal rational expansion in `u128`.
fn pct_of_u64(base: u64, pct: f64) -> u64 {
    if !pct.is_finite() || pct <= 0.0 || base == 0 {
        return 0;
    }
    if pct >= 100.0 {
        return base;
    }
    let (num, denom) = decimal_pct_rational(pct);
    // `base <= u64::MAX (~1.84e19)` and `num <= 10^11` => `base * num <= 1.84e30 << u128::MAX`.
    let prod = (base as u128) * num;
    let floor = prod / denom;
    u64::try_from(floor).unwrap_or(base).min(base)
}

/// Converts a finite percentage `pct` in `(0, 100)` to `(num, denom)` where `pct / 100 == num / denom`
/// with up to 9 fractional decimal digits (`num <= 10^11`, `denom <= 10^11`).
fn decimal_pct_rational(pct: f64) -> (u128, u128) {
    let s = format!("{pct}");
    let (int_s, frac_s) = match s.split_once('.') {
        Some((i, f)) => (i, f),
        None => (s.as_str(), ""),
    };
    let frac_trimmed = frac_s.trim_end_matches('0');
    let take = frac_trimmed.len().min(9);
    let frac_used = &frac_trimmed[..take];
    let int_val: u128 = int_s.parse().unwrap_or(0);
    let frac_val: u128 = if frac_used.is_empty() {
        0
    } else {
        frac_used.parse().unwrap_or(0)
    };
    let scale = 10_u128.pow(take as u32);
    let num = int_val * scale + frac_val;
    let denom = 100_u128 * scale;
    (num, denom)
}

impl fmt::Display for BudgetSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bytes(0) => write!(f, "0"),
            Self::Bytes(b) => write!(f, "{}", format_bytes(*b)),
            Self::TotalPercent(p) => write!(f, "total:{p}%"),
            Self::FreePercent(p) => write!(f, "free:{p}%"),
            Self::LeaveMargin(b) => write!(f, "-{}", format_bytes(*b)),
        }
    }
}

impl From<BudgetSpec> for String {
    fn from(v: BudgetSpec) -> Self {
        v.to_string()
    }
}

impl TryFrom<String> for BudgetSpec {
    type Error = anyhow::Error;
    fn try_from(s: String) -> Result<Self, Self::Error> {
        s.parse()
    }
}

impl<'de> Deserialize<'de> for BudgetSpec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BudgetVisitor;
        impl<'de> serde::de::Visitor<'de> for BudgetVisitor {
            type Value = BudgetSpec;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a budget string (e.g. \"total:90%\", \"free:65%\", \"-1536MiB\", \"80GiB\") or integer byte value")
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                v.parse().map_err(E::custom)
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(BudgetSpec::Bytes(v))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(BudgetSpec::from_signed_int(v))
            }
        }
        deserializer.deserialize_any(BudgetVisitor)
    }
}

impl FromStr for BudgetSpec {
    type Err = anyhow::Error;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let s = raw.trim();
        ensure!(!s.is_empty(), "empty budget expression");
        if s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none") {
            return Ok(Self::Bytes(0));
        }
        if let Some(rest) = strip_prefix_ascii_ci(s, "free:") {
            let pct_str = rest
                .trim()
                .strip_suffix('%')
                .context("free: budget must end with '%'")?;
            let pct = parse_percent(pct_str, "free:")?;
            return Ok(Self::FreePercent(pct));
        }
        if let Some(rest) = strip_prefix_ascii_ci(s, "total:") {
            let pct_str = rest
                .trim()
                .strip_suffix('%')
                .context("total: budget must end with '%'")?;
            let pct = parse_percent(pct_str, "total:")?;
            return Ok(Self::TotalPercent(pct));
        }
        if let Some(pct_str) = s.strip_suffix('%') {
            ensure!(
                !pct_str.trim().starts_with('-'),
                "negative percentage budget is not allowed: {raw:?}"
            );
            let pct = parse_percent(pct_str, "")?;
            return Ok(Self::TotalPercent(pct));
        }
        if let Some(neg) = s.strip_prefix('-') {
            let keep = parse_byte_quantity(neg.trim())
                .with_context(|| format!("invalid leave-margin budget {raw:?}"))?;
            return Ok(Self::LeaveMargin(keep));
        }
        let bytes = parse_byte_quantity(s)
            .with_context(|| format!("invalid byte budget {raw:?}"))?;
        Ok(Self::Bytes(bytes))
    }
}

/// UTF-8 char-boundary-safe ASCII case-insensitive prefix stripper.
fn strip_prefix_ascii_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.as_bytes().get(..prefix.len())?;
    if head.eq_ignore_ascii_case(prefix.as_bytes()) && s.is_char_boundary(prefix.len()) {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

fn parse_percent(raw: &str, label: &str) -> anyhow::Result<f64> {
    let trimmed = raw.trim();
    ensure!(!trimmed.is_empty(), "missing {label} percentage number");
    ensure!(
        !trimmed.starts_with('-') && !trimmed.starts_with('+'),
        "{label} percentage must be unsigned: {raw:?}"
    );
    let pct: f64 = trimmed
        .parse()
        .with_context(|| format!("invalid {label} percentage {raw:?}"))?;
    ensure!(
        pct.is_finite() && (0.0..=100.0).contains(&pct),
        "{label} percentage out of range 0..=100: {pct}"
    );
    Ok(pct)
}

/// Island load-share weight (independent of model tensor weights).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WeightSpec {
    /// Automatic bandwidth-proportional weighting.
    Auto,
    /// Explicit positive finite numeric or percentage share (`1.0`, `0.5`, `"60%"` -> `0.60`).
    Factor(f64),
}

impl Default for WeightSpec {
    fn default() -> Self {
        Self::Auto
    }
}

impl WeightSpec {
    /// Ensure numeric weights are strictly finite and `> 0.0`.
    pub fn validate(self) -> anyhow::Result<()> {
        if let Self::Factor(w) = self {
            ensure!(
                w.is_finite() && w > 0.0,
                "weight must be finite and > 0.0, got {w}"
            );
        }
        Ok(())
    }
}

impl FromStr for WeightSpec {
    type Err = anyhow::Error;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let s = raw.trim();
        ensure!(!s.is_empty(), "empty weight expression");
        if s.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if let Some(pct) = s.strip_suffix('%') {
            let v: f64 = pct.trim().parse().context("invalid weight percentage")?;
            ensure!(
                v.is_finite() && v > 0.0,
                "weight percentage must be finite and > 0, got {v}"
            );
            return Ok(Self::Factor(v / 100.0));
        }
        let v: f64 = s.parse().with_context(|| format!("invalid weight {raw:?}"))?;
        ensure!(
            v.is_finite() && v > 0.0,
            "weight factor must be finite and > 0, got {v}"
        );
        Ok(Self::Factor(v))
    }
}

impl Serialize for WeightSpec {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match *self {
            Self::Auto => serializer.serialize_str("auto"),
            Self::Factor(v) => serializer.serialize_f64(v),
        }
    }
}

impl<'de> Deserialize<'de> for WeightSpec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct WeightVisitor;
        impl<'de> serde::de::Visitor<'de> for WeightVisitor {
            type Value = WeightSpec;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a positive finite number or \"auto\" / \"<pct>%\" string")
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                v.parse().map_err(E::custom)
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
                if !v.is_finite() || v <= 0.0 {
                    return Err(E::custom(format!("weight must be finite and > 0.0, got {v}")));
                }
                Ok(WeightSpec::Factor(v))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                if v == 0 {
                    return Err(E::custom("weight must be > 0"));
                }
                Ok(WeightSpec::Factor(v as f64))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                if v <= 0 {
                    return Err(E::custom(format!("weight must be > 0, got {v}")));
                }
                Ok(WeightSpec::Factor(v as f64))
            }
        }
        deserializer.deserialize_any(WeightVisitor)
    }
}

/// Parse byte quantities using exact integer `u128` -> `u64` checked arithmetic.
///
/// Supports binary IEC suffixes (`KiB`, `MiB`, `GiB`, `TiB`), decimal SI suffixes
/// (`KB`, `MB`, `GB`, `TB`), bare bytes (`B` or unitless), and exact fractional decimal
/// values such as `"1.5GiB"` or `"2.5GB"`. Rejects any fractional quantity that does not
/// resolve to an exact integer number of bytes (so e.g. `"0.0001KB"` never rounds to `0`).
pub fn parse_byte_quantity(s: &str) -> anyhow::Result<u64> {
    let s = s.trim();
    ensure!(!s.is_empty(), "empty byte quantity");
    ensure!(
        !s.starts_with('-') && !s.starts_with('+'),
        "byte quantity must be unsigned: {s:?}"
    );

    let split = s
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(s.len());
    let (num_s, unit_s) = s.split_at(split);
    ensure!(!num_s.is_empty(), "missing numeric part in {s:?}");

    let mult: u128 = match unit_s.trim().to_ascii_lowercase().as_str() {
        "" | "b" => 1,
        "kib" => 1024,
        "mib" => 1024_u128.pow(2),
        "gib" => 1024_u128.pow(3),
        "tib" => 1024_u128.pow(4),
        "kb" => 1_000,
        "mb" => 1_000_000,
        "gb" => 1_000_000_000,
        "tb" => 1_000_000_000_000,
        u => bail!("unknown byte size unit {u:?} (expected B, KiB/MiB/GiB/TiB, or KB/MB/GB/TB)"),
    };

    let (int_part, frac_part) = match num_s.split_once('.') {
        Some((i, f)) => {
            ensure!(!f.contains('.'), "multiple decimal points in {s:?}");
            ensure!(!i.is_empty() && !f.is_empty(), "malformed decimal number in {s:?}");
            ensure!(
                i.bytes().all(|b| b.is_ascii_digit()) && f.bytes().all(|b| b.is_ascii_digit()),
                "non-digit characters in {s:?}"
            );
            (i, Some(f))
        }
        None => {
            ensure!(
                num_s.bytes().all(|b| b.is_ascii_digit()),
                "non-digit characters in {s:?}"
            );
            (num_s, None)
        }
    };

    let whole: u128 = int_part
        .parse()
        .with_context(|| format!("integer overflow parsing {s:?}"))?;
    let whole_bytes = whole
        .checked_mul(mult)
        .with_context(|| format!("byte quantity overflow in {s:?}"))?;

    let frac_bytes = if let Some(frac) = frac_part {
        let trimmed = frac.trim_end_matches('0');
        if trimmed.is_empty() {
            0_u128
        } else {
            ensure!(mult > 1, "fractional byte quantity not allowed for raw bytes: {s:?}");
            ensure!(trimmed.len() <= 18, "too many fractional digits in {s:?}");
            let denom = 10_u128
                .checked_pow(trimmed.len() as u32)
                .context("fractional denominator overflow")?;
            let frac_val: u128 = trimmed.parse().context("invalid fractional digits")?;
            let scaled = frac_val
                .checked_mul(mult)
                .with_context(|| format!("fractional byte overflow in {s:?}"))?;
            ensure!(
                scaled % denom == 0,
                "byte quantity {s:?} does not resolve to an exact integer number of bytes"
            );
            scaled / denom
        }
    } else {
        0_u128
    };

    let total = whole_bytes
        .checked_add(frac_bytes)
        .with_context(|| format!("byte quantity overflow in {s:?}"))?;
    u64::try_from(total).with_context(|| format!("byte quantity exceeds u64::MAX in {s:?}"))
}

pub fn format_bytes(b: u64) -> String {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;
    const KIB: u64 = 1024;
    if b == 0 {
        "0B".to_string()
    } else if b % GIB == 0 {
        format!("{}GiB", b / GIB)
    } else if b % MIB == 0 {
        format!("{}MiB", b / MIB)
    } else if b % KIB == 0 {
        format!("{}KiB", b / KIB)
    } else {
        format!("{b}B")
    }
}

/// Human-friendly byte formatter for CLI summaries (`36.63 GiB`, `850.0 MiB`, `0 B`).
pub fn format_bytes_human(b: u64) -> String {
    const GIB: f64 = (1024 * 1024 * 1024) as f64;
    const MIB: f64 = (1024 * 1024) as f64;
    const KIB: f64 = 1024.0;
    if b == 0 {
        return "0 B".to_string();
    }
    let bf = b as f64;
    if bf >= GIB {
        format!("{:.2} GiB", bf / GIB)
    } else if bf >= MIB {
        format!("{:.1} MiB", bf / MIB)
    } else if bf >= KIB {
        format!("{:.1} KiB", bf / KIB)
    } else {
        format!("{b} B")
    }
}
