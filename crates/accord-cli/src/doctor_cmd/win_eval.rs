//! Read-only Windows 11 performance advisory evaluator for `accord doctor`.
//!
//! Input: `WindowsPerfSnapshot` collected from registry, power policy, and system RAM probes.
//! Output: advisory `DoctorCheck` entries (`ok` or `warn`) covering HAGS, power plan, core
//! parking, and WDDM shared-memory ceilings.
//! Invariants: pure and side-effect free; never mutates OS state or emits `fail` status.

use super::DoctorCheck;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WinGuid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

impl std::fmt::Display for WinGuid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            self.data1,
            self.data2,
            self.data3,
            self.data4[0],
            self.data4[1],
            self.data4[2],
            self.data4[3],
            self.data4[4],
            self.data4[5],
            self.data4[6],
            self.data4[7]
        )
    }
}

pub(super) const GUID_PLAN_BALANCED: WinGuid = WinGuid {
    data1: 0x381b_4222,
    data2: 0xf694,
    data3: 0x41f0,
    data4: [0x96, 0x85, 0xff, 0x5b, 0xb2, 0x60, 0xdf, 0x2e],
};
pub(super) const GUID_PLAN_HIGH_PERF: WinGuid = WinGuid {
    data1: 0x8c5e_7fda,
    data2: 0xe8bf,
    data3: 0x4a96,
    data4: [0x9a, 0x85, 0xa6, 0xe2, 0x3a, 0x8c, 0x63, 0x5c],
};
pub(super) const GUID_PLAN_POWER_SAVER: WinGuid = WinGuid {
    data1: 0xa184_1308,
    data2: 0x3541,
    data3: 0x4fab,
    data4: [0xbc, 0x81, 0xf7, 0x15, 0x56, 0xf2, 0x0b, 0x4a],
};
pub(super) const GUID_PLAN_ULTIMATE_PERF: WinGuid = WinGuid {
    data1: 0xe9a4_2b02,
    data2: 0xd5df,
    data3: 0x448d,
    data4: [0xaa, 0x00, 0x03, 0xf1, 0x47, 0x49, 0xeb, 0x61],
};
pub(super) const OVERLAY_BEST_PERF: &str = "ded574b5-45a0-4f42-8737-46345c09c238";
pub(super) const OVERLAY_BEST_EFFICIENCY: &str = "961cc777-2547-4f9d-8174-7d86181b8a7a";
const OVERLAY_BALANCED_ZERO: &str = "00000000-0000-0000-0000-000000000000";
const OVERLAY_BETTER_PERF: &str = "3af9b8d9-7c97-431d-ad78-34a8bfea439f";

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct WindowsPerfSnapshot {
    pub hw_sch_mode: Option<u32>,
    pub active_scheme: Option<WinGuid>,
    pub overlay_ac_scheme: Option<String>,
    pub cpmincores_ac: Option<u32>,
    pub cpmincores1_ac: Option<u32>,
    pub ram_total_bytes: Option<u64>,
    pub ram_free_bytes: Option<u64>,
    pub discrete_gpu_count: Option<usize>,
}

fn normalize_guid_str(raw: &str) -> String {
    raw.trim()
        .trim_start_matches('{')
        .trim_end_matches('}')
        .to_ascii_lowercase()
}

fn fmt_pct(v: Option<u32>) -> String {
    match v {
        Some(p) => format!("{p}%"),
        None => "n/a".to_string(),
    }
}

/// Pure, read-only Windows 11 performance advisory evaluator (cross-platform unit-testable).
/// Always emits `"ok"` or `"warn"` — never mutates system state and never fails `accord doctor`.
pub(super) fn evaluate_windows_perf_diagnostics(
    snap: &WindowsPerfSnapshot,
) -> Vec<DoctorCheck> {
    let mut out = Vec::new();

    // 1. Hardware-Accelerated GPU Scheduling (HAGS)
    let hags_detail = match snap.hw_sch_mode {
        Some(2) => "HAGS enabled (HwSchMode=2); advisory: cross-stream GPU event sync adds ~28 us — single-stream execution recommended (read-only)".to_string(),
        Some(1) => "HAGS disabled (HwSchMode=1; low cross-stream GPU sync latency)".to_string(),
        None => "HAGS registry key unset (OS/driver default)".to_string(),
        Some(v) => format!("HwSchMode={v} (non-standard value)"),
    };
    out.push(DoctorCheck {
        name: "win_hags".into(),
        status: "ok",
        detail: hags_detail,
    });

    // 2. Power plan + Win11 AC overlay (overlay only applies under Balanced)
    if let Some(scheme) = snap.active_scheme {
        let (status, detail) = if scheme == GUID_PLAN_POWER_SAVER {
            (
                "warn",
                "Power Saver active — CPU boost & hybrid scheduling throttled; advisory: `powercfg /setactive 381b4222-f694-41f0-9685-ff5bb260df2e`".to_string(),
            )
        } else if scheme == GUID_PLAN_ULTIMATE_PERF {
            (
                "warn",
                "Ultimate Performance active — can disrupt hybrid CPU scheduling; Balanced + Best Performance recommended: `powercfg /setactive 381b4222-f694-41f0-9685-ff5bb260df2e`".to_string(),
            )
        } else if scheme == GUID_PLAN_BALANCED {
            let ov = snap.overlay_ac_scheme.as_deref().map(normalize_guid_str);
            match ov.as_deref() {
                Some(OVERLAY_BEST_EFFICIENCY) => (
                    "warn",
                    "Balanced + Best Power Efficiency overlay — burst boost is throttled; advisory: Settings > System > Power > Power mode = Best Performance".to_string(),
                ),
                Some(OVERLAY_BEST_PERF) => (
                    "ok",
                    "Balanced + Best Performance overlay (optimal for hybrid CPU + desktop)".to_string(),
                ),
                Some(OVERLAY_BALANCED_ZERO) | Some(OVERLAY_BETTER_PERF) | None => (
                    "ok",
                    "Balanced plan active (advisory: Settings > System > Power > Power mode = Best Performance minimizes burst wake latency)".to_string(),
                ),
                Some(other) => (
                    "ok",
                    format!("Balanced plan active (AC overlay={other})"),
                ),
            }
        } else if scheme == GUID_PLAN_HIGH_PERF {
            ("ok", "High Performance plan active".to_string())
        } else {
            ("ok", format!("Custom power plan active ({scheme})"))
        };
        out.push(DoctorCheck {
            name: "win_power_plan".into(),
            status,
            detail,
        });
    }

    // 3. Core parking (CPMINCORES1 = P-cores / Efficiency Class 1, CPMINCORES = all/Class 0)
    if snap.cpmincores1_ac.is_some() || snap.cpmincores_ac.is_some() {
        let (status, detail) = match snap.cpmincores1_ac {
            Some(p1) if p1 < 100 => (
                "warn",
                format!(
                    "CPMINCORES1={p1}% (CPMINCORES={}) — P-core parking active (adds wake jitter after idle gaps); optional advisory: `powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR CPMINCORES1 100 && powercfg /setactive SCHEME_CURRENT`",
                    fmt_pct(snap.cpmincores_ac)
                ),
            ),
            Some(p1) => (
                "ok",
                format!(
                    "CPMINCORES1={p1}% (CPMINCORES={}) — P-core parking disabled",
                    fmt_pct(snap.cpmincores_ac)
                ),
            ),
            None => match snap.cpmincores_ac {
                Some(c0) if c0 < 100 => (
                    "warn",
                    format!(
                        "CPMINCORES={c0}% — core parking active (adds wake jitter after idle gaps); optional advisory: `powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR CPMINCORES 100 && powercfg /setactive SCHEME_CURRENT`"
                    ),
                ),
                Some(c0) => ("ok", format!("CPMINCORES={c0}% — core parking disabled")),
                None => unreachable!(),
            },
        };
        out.push(DoctorCheck {
            name: "win_core_parking".into(),
            status,
            detail,
        });
    }

    // 4. Windows WDDM Shared Segment Reserve & <= 64 GiB everyday-desktop RAM guard
    if let (Some(ram_total), Some(ram_free)) = (snap.ram_total_bytes, snap.ram_free_bytes)
        && ram_total > 0
    {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        let wddm_cfg = accord_planner::WddmGuardConfig::for_local_os("windows");
        let discrete_gpu_count = snap.discrete_gpu_count.unwrap_or(1);
        let reserve = accord_planner::compute_wddm_reserve_bytes(discrete_gpu_count, &wddm_cfg);
        let safe_pin = accord_planner::compute_wddm_safe_pinned_ceiling(ram_total, reserve);
        let everyday_64gib = ram_total <= accord_planner::EVERYDAY_DESKTOP_RAM_THRESHOLD_BYTES;
        let (status, detail) = if everyday_64gib && ram_free < 16 * GIB {
            (
                "warn",
                format!(
                    "WDDM shared reserve={} MiB, 50% safe pin ceiling={} GiB (RAM {:.1}/{:.1} GiB free) — low headroom on <= 64 GiB desktop; offload layers to peer worker and avoid full-weight pinning",
                    reserve / MIB,
                    safe_pin / GIB,
                    ram_free as f64 / GIB as f64,
                    ram_total as f64 / GIB as f64
                ),
            )
        } else if everyday_64gib {
            (
                "ok",
                format!(
                    "WDDM shared reserve={} MiB, 50% safe pin ceiling={} GiB (RAM {:.1}/{:.1} GiB free; <= 64 GiB desktop guard active — prefer peer stage offload over full-weight pinning)",
                    reserve / MIB,
                    safe_pin / GIB,
                    ram_free as f64 / GIB as f64,
                    ram_total as f64 / GIB as f64
                ),
            )
        } else {
            (
                "ok",
                format!(
                    "WDDM shared reserve={} MiB, 50% safe pin ceiling={} GiB (RAM {:.1}/{:.1} GiB free)",
                    reserve / MIB,
                    safe_pin / GIB,
                    ram_free as f64 / GIB as f64,
                    ram_total as f64 / GIB as f64
                ),
            )
        };
        out.push(DoctorCheck {
            name: "win_wddm_shared".into(),
            status,
            detail,
        });
    }

    out
}
