//! USB device descriptors, Windows device interface path parsing, and AOA classification.
//!
//! Input: raw Windows device interface paths (e.g. `\\?\usb#vid_18d1&pid_2d01&mi_00#...`),
//! hardware IDs, and registry GUID strings.
//! Output: structured `UsbDeviceInfo` records, AOA bulk-interface eligibility, and actionable
//! diagnostic messages for `adb kill-server` and Zadig WinUSB binding.
//! Invariants: pure OS-independent logic (unit-tested on all platforms); strictly excludes
//! `PID_2D01` interface `MI_01` (ADB) when selecting the AOA bulk data interface.

use serde::Serialize;

/// Google / Android Open Accessory Vendor ID.
pub const GOOGLE_AOA_VID: u16 = 0x18D1;
/// AOA-only Product ID (single interface, no ADB).
pub const AOA_PID_ACCESSORY: u16 = 0x2D00;
/// AOA + ADB composite Product ID (`MI_00` = AOA Bulk, `MI_01` = ADB).
pub const AOA_PID_ACCESSORY_ADB: u16 = 0x2D01;

/// Parsed USB VID, PID, and optional composite interface number (`MI_xx`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct UsbIdInfo {
    pub vid: u16,
    pub pid: u16,
    pub interface: Option<u8>,
}

/// Enumerated USB device / interface entry reported by `list` and used by `switch` / `serve`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct UsbDeviceInfo {
    pub vid: u16,
    pub pid: u16,
    pub vid_hex: String,
    pub pid_hex: String,
    pub interface: Option<u8>,
    pub device_path: Option<String>,
    pub service: String,
    pub description: String,
    pub is_aoa: bool,
    pub is_aoa_bulk_interface: bool,
    pub winusb_ready: bool,
}

impl UsbDeviceInfo {
    pub fn new(
        id: UsbIdInfo,
        device_path: Option<String>,
        service: String,
        description: String,
    ) -> Self {
        let is_aoa = is_aoa_vid_pid(id.vid, id.pid);
        let is_aoa_bulk = is_aoa_bulk_interface(id.vid, id.pid, id.interface);
        let winusb_ready =
            device_path.is_some() && service.eq_ignore_ascii_case("winusb");
        Self {
            vid: id.vid,
            pid: id.pid,
            vid_hex: format!("0x{:04X}", id.vid),
            pid_hex: format!("0x{:04X}", id.pid),
            interface: id.interface,
            device_path,
            service,
            description,
            is_aoa,
            is_aoa_bulk_interface: is_aoa_bulk,
            winusb_ready,
        }
    }
}

/// Returns `true` if `(vid, pid)` is an Android Open Accessory device (`0x18D1:0x2D00/2D01`).
pub fn is_aoa_vid_pid(vid: u16, pid: u16) -> bool {
    vid == GOOGLE_AOA_VID && (pid == AOA_PID_ACCESSORY || pid == AOA_PID_ACCESSORY_ADB)
}

/// Returns `true` if `(vid, pid, interface)` selects the AOA bulk data interface:
/// - `0x18D1:0x2D00` with `interface == None` or `Some(0)`
/// - `0x18D1:0x2D01` with `interface == Some(0)` ONLY (`MI_01` ADB and composite parent excluded).
pub fn is_aoa_bulk_interface(vid: u16, pid: u16, interface: Option<u8>) -> bool {
    if vid != GOOGLE_AOA_VID {
        return false;
    }
    match pid {
        AOA_PID_ACCESSORY => matches!(interface, None | Some(0)),
        AOA_PID_ACCESSORY_ADB => interface == Some(0),
        _ => false,
    }
}

/// Returns `true` if `vid` belongs to a common Android phone/tablet OEM or USB chipset.
/// Excludes PC-peripheral-heavy VIDs such as ASUS (`0x0B05`, e.g. AURA LED WinUSB controllers);
/// those devices can still be targeted explicitly via `--vid` / `--pid`.
pub fn is_known_android_vid(vid: u16) -> bool {
    matches!(
        vid,
        0x18D1 // Google / AOA
            | 0x04E8 // Samsung
            | 0x22B8 // Motorola
            | 0x2717 // Xiaomi
            | 0x2A70 // OnePlus
            | 0x0BB4 // HTC
            | 0x12D1 // Huawei
            | 0x1004 // LG
            | 0x0FCE // Sony
            | 0x22D9 // OPPO / Realme
            | 0x2D95 // vivo
            | 0x2B4C // Nothing
            | 0x17EF // Lenovo
            | 0x1949 // Amazon
            | 0x2AE5 // Fairphone
            | 0x05C6 // Qualcomm
            | 0x0E8D // MediaTek
            | 0x2E04 // Sharp / Android OEM
    )
}

/// Returns `true` if the `#`-separated USB instance/serial segment of `device_path`
/// (`\\?\usb#vid_xxxx&pid_yyyy#<instance>#{guid}`) matches `serial_filter` case-insensitively.
pub fn matches_serial_filter(device_path: Option<&str>, serial_filter: Option<&str>) -> bool {
    let Some(raw) = serial_filter else {
        return true;
    };
    let needle = raw.trim();
    if needle.is_empty() {
        return true;
    }
    let Some(instance) = device_path.and_then(|p| p.split('#').nth(2)) else {
        return false;
    };
    instance
        .to_ascii_lowercase()
        .contains(&needle.to_ascii_lowercase())
}

/// Select pre-switch USB candidates for `switch_to_aoa`.
///
/// When none of `vid_filter`, `pid_filter`, or `serial_filter` is set, restricts candidates
/// strictly to WinUSB-ready devices matching `is_known_android_vid` so unrelated WinUSB devices
/// are never sent vendor control requests.
pub fn select_aoa_switch_candidates<'a>(
    devices: &'a [UsbDeviceInfo],
    vid_filter: Option<u16>,
    pid_filter: Option<u16>,
    serial_filter: Option<&str>,
) -> Vec<&'a UsbDeviceInfo> {
    let has_serial = serial_filter.is_some_and(|s| !s.trim().is_empty());
    let explicit = vid_filter.is_some() || pid_filter.is_some() || has_serial;
    devices
        .iter()
        .filter(|d| d.device_path.is_some())
        .filter(|d| !is_aoa_bulk_interface(d.vid, d.pid, d.interface))
        .filter(|d| vid_filter.is_none_or(|v| d.vid == v))
        .filter(|d| pid_filter.is_none_or(|p| d.pid == p))
        .filter(|d| matches_serial_filter(d.device_path.as_deref(), serial_filter))
        .filter(|d| explicit || (d.winusb_ready && is_known_android_vid(d.vid)))
        .collect()
}

/// Parse `VID_xxxx`, `PID_xxxx`, and optional `MI_xx` from a Windows USB device path or hardware ID.
pub fn parse_usb_id_from_path(path: &str) -> Option<UsbIdInfo> {
    let upper = path.to_ascii_uppercase();
    let vid = extract_hex_u16(&upper, "VID_")?;
    let pid = extract_hex_u16(&upper, "PID_")?;
    let interface = extract_hex_u8(&upper, "MI_");
    Some(UsbIdInfo {
        vid,
        pid,
        interface,
    })
}

/// Parse a hex u16 CLI argument accepting optional `0x` / `0X` prefix (e.g. `"18d1"` or `"0x18D1"`).
pub fn parse_hex_u16(raw: &str) -> anyhow::Result<u16> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    u16::from_str_radix(stripped, 16)
        .map_err(|e| anyhow::anyhow!("invalid hex u16 '{raw}': {e}"))
}

/// Parse a Windows registry GUID string (`{A5DCBF10-6530-11D2-901F-00C04FB951ED}`) into raw fields.
pub fn parse_guid_parts(raw: &str) -> Option<(u32, u16, u16, [u8; 8])> {
    let s = raw.trim().trim_start_matches('{').trim_end_matches('}');
    let mut parts = s.split('-');
    let p1 = parts.next()?;
    let p2 = parts.next()?;
    let p3 = parts.next()?;
    let p4 = parts.next()?;
    let p5 = parts.next()?;
    if parts.next().is_some()
        || p1.len() != 8
        || p2.len() != 4
        || p3.len() != 4
        || p4.len() != 4
        || p5.len() != 12
    {
        return None;
    }
    let data1 = u32::from_str_radix(p1, 16).ok()?;
    let data2 = u16::from_str_radix(p2, 16).ok()?;
    let data3 = u16::from_str_radix(p3, 16).ok()?;
    let mut data4 = [0u8; 8];
    data4[0] = u8::from_str_radix(&p4[0..2], 16).ok()?;
    data4[1] = u8::from_str_radix(&p4[2..4], 16).ok()?;
    for idx in 0..6 {
        let off = idx * 2;
        data4[2 + idx] = u8::from_str_radix(&p5[off..off + 2], 16).ok()?;
    }
    Some((data1, data2, data3, data4))
}

/// Format an actionable diagnostic message when no WinUSB-bound AOA interface is found.
pub fn format_no_aoa_diagnostic(devices: &[UsbDeviceInfo]) -> String {
    let mut msg = String::from("No WinUSB-bound AOA bulk device found (expected 0x18D1:0x2D00 or 0x18D1:0x2D01 MI_00).\n");
    let relevant: Vec<&UsbDeviceInfo> = devices
        .iter()
        .filter(|d| d.is_aoa || is_known_android_vid(d.vid))
        .collect();
    if relevant.is_empty() {
        msg.push_str("Detected Android/AOA USB devices: none.\n");
    } else {
        msg.push_str("Detected Android/AOA USB devices:\n");
        for dev in relevant {
            let mi = dev
                .interface
                .map(|m| format!("MI_{m:02X}"))
                .unwrap_or_else(|| "single".to_string());
            let drv = if dev.service.is_empty() {
                "unbound"
            } else {
                dev.service.as_str()
            };
            msg.push_str(&format!(
                "  - {}:{} ({}) driver={} winusb_ready={} desc=\"{}\"\n",
                dev.vid_hex, dev.pid_hex, mi, drv, dev.winusb_ready, dev.description
            ));
        }
    }
    msg.push_str(
        "Next steps:\n\
         1. If the phone is not yet in AOA mode, run `accord-usb-bridge switch` (or pass `--auto-switch`).\n\
         2. If `0x18D1:0x2D01` (MI_00) or `0x18D1:0x2D00` is listed with driver != WinUSB, open Zadig ->\n\
            Options -> List All Devices -> select Interface 0 (`MI_00` for 0x18D1:0x2D01, or 0x18D1:0x2D00)\n\
            and install the WinUSB driver.\n\
         3. If opening a pre-switch ADB device fails with ACCESS_DENIED (5), run `adb kill-server` and retry.",
    );
    msg
}

/// Format an actionable error when Windows returns `ERROR_ACCESS_DENIED (5)` on device open.
pub fn format_access_denied_hint(path: &str) -> String {
    format!(
        "access denied (Win32 error 5) opening USB device '{path}'. \
         Another process (commonly `adb.exe`) holds an exclusive WinUSB handle; \
         run `adb kill-server` and retry."
    )
}

fn extract_hex_u16(upper: &str, prefix: &str) -> Option<u16> {
    let idx = upper.find(prefix)?;
    let start = idx + prefix.len();
    let slice = upper.get(start..start + 4)?;
    u16::from_str_radix(slice, 16).ok()
}

fn extract_hex_u8(upper: &str, prefix: &str) -> Option<u8> {
    let idx = upper.find(prefix)?;
    let start = idx + prefix.len();
    let slice = upper.get(start..start + 2)?;
    u8::from_str_radix(slice, 16).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_aoa_composite_and_single_paths() {
        let mi00 = r"\\?\usb#vid_18d1&pid_2d01&mi_00#7&1234abcd&0&0000#{dee824ef-729b-4a0e-9c14-b7117d33a817}";
        let parsed = parse_usb_id_from_path(mi00).expect("must parse MI_00");
        assert_eq!(parsed.vid, 0x18D1);
        assert_eq!(parsed.pid, 0x2D01);
        assert_eq!(parsed.interface, Some(0));
        assert!(is_aoa_bulk_interface(parsed.vid, parsed.pid, parsed.interface));

        let mi01 = r"\\?\usb#vid_18d1&pid_2d01&mi_01#7&1234abcd&0&0001#{f72fe0d4-cbcb-407d-8814-9ed673d0dd6b}";
        let parsed_adb = parse_usb_id_from_path(mi01).expect("must parse MI_01");
        assert_eq!(parsed_adb.interface, Some(1));
        assert!(!is_aoa_bulk_interface(
            parsed_adb.vid,
            parsed_adb.pid,
            parsed_adb.interface
        ));

        let parent_2d01 = r"USB\VID_18D1&PID_2D01\SERIAL123";
        let parsed_parent = parse_usb_id_from_path(parent_2d01).expect("must parse parent");
        assert_eq!(parsed_parent.interface, None);
        assert!(!is_aoa_bulk_interface(
            parsed_parent.vid,
            parsed_parent.pid,
            parsed_parent.interface
        ));

        let single_2d00 = r"\\?\usb#vid_18d1&pid_2d00#abc123#{a5dcbf10-6530-11d2-901f-00c04fb951ed}";
        let parsed_2d00 = parse_usb_id_from_path(single_2d00).expect("must parse 2D00");
        assert_eq!(parsed_2d00.pid, 0x2D00);
        assert_eq!(parsed_2d00.interface, None);
        assert!(is_aoa_bulk_interface(
            parsed_2d00.vid,
            parsed_2d00.pid,
            parsed_2d00.interface
        ));
    }

    #[test]
    fn parses_registry_guid_string() {
        let (d1, d2, d3, d4) =
            parse_guid_parts("{A5DCBF10-6530-11D2-901F-00C04FB951ED}").expect("valid GUID");
        assert_eq!(d1, 0xA5DC_BF10);
        assert_eq!(d2, 0x6530);
        assert_eq!(d3, 0x11D2);
        assert_eq!(d4, [0x90, 0x1F, 0x00, 0xC0, 0x4F, 0xB9, 0x51, 0xED]);
        assert!(parse_guid_parts("not-a-guid").is_none());
    }

    #[test]
    fn default_switch_candidates_exclude_non_android_winusb_devices() {
        let apple = UsbDeviceInfo::new(
            UsbIdInfo {
                vid: 0x05AC,
                pid: 0x12AB,
                interface: Some(1),
            },
            Some(r"\\?\usb#vid_05ac&pid_12ab&mi_01#0#{guid}".to_string()),
            "WINUSB".to_string(),
            "Apple Mobile Device USB Device".to_string(),
        );
        let aura = UsbDeviceInfo::new(
            UsbIdInfo {
                vid: 0x0B05,
                pid: 0x19AF,
                interface: Some(0),
            },
            Some(r"\\?\usb#vid_0b05&pid_19af&mi_00#0#{guid}".to_string()),
            "WINUSB".to_string(),
            "AURA LED Controller".to_string(),
        );
        let android = UsbDeviceInfo::new(
            UsbIdInfo {
                vid: 0x18D1,
                pid: 0x4E11,
                interface: None,
            },
            Some(r"\\?\usb#vid_18d1&pid_4e11#0#{guid}".to_string()),
            "WinUSB".to_string(),
            "Android ADB Interface".to_string(),
        );
        let all = vec![apple, aura, android];

        let auto = select_aoa_switch_candidates(&all, None, None, None);
        assert_eq!(auto.len(), 1);
        assert_eq!(auto[0].vid, 0x18D1);
        assert_eq!(auto[0].pid, 0x4E11);

        // Explicit --vid override still permits targeting a specific device.
        let explicit = select_aoa_switch_candidates(&all, Some(0x0B05), None, None);
        assert_eq!(explicit.len(), 1);
        assert_eq!(explicit[0].vid, 0x0B05);
    }

    #[test]
    fn serial_filter_matches_instance_segment_case_insensitively() {
        let phone_a = UsbDeviceInfo::new(
            UsbIdInfo {
                vid: 0x18D1,
                pid: 0x4E11,
                interface: None,
            },
            Some(r"\\?\usb#vid_18d1&pid_4e11#1111aaaa00002222#{guid}".to_string()),
            "WinUSB".to_string(),
            "Android Phone A".to_string(),
        );
        let phone_b = UsbDeviceInfo::new(
            UsbIdInfo {
                vid: 0x18D1,
                pid: 0x4E11,
                interface: None,
            },
            Some(r"\\?\usb#vid_18d1&pid_4e11#9999bbbb00003333#{guid}".to_string()),
            "WinUSB".to_string(),
            "Android Phone B".to_string(),
        );
        let all = vec![phone_a, phone_b];

        let matched =
            select_aoa_switch_candidates(&all, None, None, Some("1111AAAA00002222"));
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].description, "Android Phone A");

        // Must NOT falsely match VID/PID or GUID segments outside the instance segment.
        assert!(select_aoa_switch_candidates(&all, None, None, Some("vid_18d1")).is_empty());
        assert!(select_aoa_switch_candidates(&all, None, None, Some("guid")).is_empty());

        let none = select_aoa_switch_candidates(&all, None, None, Some("NONEXISTENT"));
        assert!(none.is_empty());

        assert!(matches_serial_filter(None, None));
        assert!(matches_serial_filter(None, Some("   ")));
        assert!(!matches_serial_filter(None, Some("ABC")));
    }

    #[test]
    fn diagnostic_mentions_zadig_and_adb_kill_server() {
        let dev = UsbDeviceInfo::new(
            UsbIdInfo {
                vid: 0x18D1,
                pid: 0x2D01,
                interface: Some(0),
            },
            None,
            String::new(),
            "Android Accessory".to_string(),
        );
        let msg = format_no_aoa_diagnostic(&[dev]);
        assert!(msg.contains("0x18D1:0x2D01"));
        assert!(msg.contains("Zadig"));
        assert!(msg.contains("adb kill-server"));
    }
}
