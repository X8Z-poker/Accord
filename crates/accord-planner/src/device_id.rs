//! Canonical stable compute device identity parser (PCI bus IDs with numeric device `0..=31`
//! & function `0..=7` bounds, RFC 4122 driver UUIDs, and explicit UMA/CPU identifiers).

use crate::types::{ComputeBacking, IslandHardwareReport, UnitHardwareReport};
use anyhow::{bail, ensure};
use std::collections::BTreeSet;

pub(crate) fn resolve_device_id(
    island_id: &str,
    compute_id: &str,
    backing: ComputeBacking,
    u_hw: &UnitHardwareReport,
    hw: &IslandHardwareReport,
    offline_estimate: bool,
    seen_device_ids: &mut BTreeSet<String>,
) -> anyhow::Result<Option<String>> {
    let from_map = match hw.compute_devices.get(compute_id) {
        Some(raw) => Some(canonicalize_device_id(island_id, compute_id, backing, raw)?),
        None => None,
    };
    let from_unit = match u_hw.device_id.as_deref() {
        Some(raw) => Some(canonicalize_device_id(island_id, compute_id, backing, raw)?),
        None => None,
    };

    if !hw.compute_devices.is_empty() && from_map.is_none() && from_unit.is_none() {
        bail!(
            "island {island_id:?}: compute unit {compute_id:?} is missing from compute_devices PCI/UUID map"
        );
    }

    let resolved = match (from_map, from_unit) {
        (Some(a), Some(b)) => {
            ensure!(
                a == b,
                "island {island_id:?} compute {compute_id:?}: conflicting device_id ({a:?} vs {b:?})"
            );
            Some(a)
        }
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => {
            if !offline_estimate
                && backing == ComputeBacking::DiscreteVram
                && (u_hw.total_bytes > 0 || u_hw.free_bytes > 0)
            {
                bail!(
                    "island {island_id:?}: live discrete GPU {compute_id:?} must report a stable PCI bus ID or driver UUID"
                );
            }
            None
        }
    };

    if let Some(ref dev) = resolved {
        ensure!(
            seen_device_ids.insert(dev.clone()),
            "island {island_id:?}: ambiguous duplicate device_id {dev:?} mapped to multiple compute units"
        );
    }

    Ok(resolved)
}

pub(crate) fn canonicalize_device_id(
    island_id: &str,
    compute_id: &str,
    backing: ComputeBacking,
    raw: &str,
) -> anyhow::Result<String> {
    let s = raw.trim();
    ensure!(
        !s.is_empty(),
        "island {island_id:?} compute {compute_id:?}: empty device_id is not allowed"
    );
    let lower = s.to_ascii_lowercase();

    if let Some(pci) = parse_canonical_pci(&lower) {
        return Ok(pci);
    }
    if let Some(uuid) = parse_canonical_uuid(&lower) {
        return Ok(uuid);
    }
    if let Some(dxgi) = parse_canonical_dxgi_luid(&lower) {
        return Ok(dxgi);
    }
    if backing != ComputeBacking::DiscreteVram {
        if let Some(rest) = lower.strip_prefix("uma:").or_else(|| lower.strip_prefix("cpu:")) {
            ensure!(
                !rest.is_empty()
                    && rest
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b':')),
                "island {island_id:?} compute {compute_id:?}: invalid UMA/CPU device_id {raw:?}"
            );
            return Ok(lower);
        }
    }
    bail!(
        "island {island_id:?} compute {compute_id:?}: invalid stable device_id {raw:?} \
         (expected PCI bus ID like \"PCI:0000:01:00.0\" with dev 0..=31/func 0..=7, DXGI LUID, or driver UUID)"
    )
}

fn parse_canonical_dxgi_luid(lower: &str) -> Option<String> {
    let rest = lower.strip_prefix("dxgi:")?;
    let (hi, lo) = rest.split_once('-')?;
    if hi.len() == 8
        && lo.len() == 8
        && hi.bytes().all(|b| b.is_ascii_hexdigit())
        && lo.bytes().all(|b| b.is_ascii_hexdigit())
    {
        Some(format!("dxgi:{hi}-{lo}"))
    } else {
        None
    }
}

fn parse_canonical_pci(lower: &str) -> Option<String> {
    let body = lower.strip_prefix("pci:").unwrap_or(lower);
    let (bdf, func) = body.split_once('.')?;
    if func.len() != 1 || !func.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let func_num = u8::from_str_radix(func, 16).ok()?;
    if func_num > 7 {
        return None;
    }
    let parts: Vec<&str> = bdf.split(':').collect();
    match parts.as_slice() {
        [dom, bus, dev]
            if dom.len() == 4
                && bus.len() == 2
                && dev.len() == 2
                && parts
                    .iter()
                    .all(|p| p.bytes().all(|b| b.is_ascii_hexdigit())) =>
        {
            let dev_num = u8::from_str_radix(dev, 16).ok()?;
            if dev_num > 31 {
                return None;
            }
            Some(format!("pci:{dom}:{bus}:{dev}.{func}"))
        }
        [bus, dev]
            if bus.len() == 2
                && dev.len() == 2
                && parts
                    .iter()
                    .all(|p| p.bytes().all(|b| b.is_ascii_hexdigit())) =>
        {
            let dev_num = u8::from_str_radix(dev, 16).ok()?;
            if dev_num > 31 {
                return None;
            }
            Some(format!("pci:0000:{bus}:{dev}.{func}"))
        }
        _ => None,
    }
}

fn parse_canonical_uuid(lower: &str) -> Option<String> {
    let body = lower
        .strip_prefix("uuid:")
        .or_else(|| lower.strip_prefix("gpu-"))
        .unwrap_or(lower);
    let parts: Vec<&str> = body.split('-').collect();
    let expected = [8, 4, 4, 4, 12];
    if parts.len() != 5 {
        return None;
    }
    for (p, &len) in parts.iter().zip(expected.iter()) {
        if p.len() != len || !p.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
    }
    Some(format!("uuid:{body}"))
}
