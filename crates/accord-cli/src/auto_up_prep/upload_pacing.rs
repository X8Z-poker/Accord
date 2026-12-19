//! Adaptive TCP slice upload pacing profiles, Windows USB/NCM/RNDIS route detection, and
//! RAII socket option guards for `accord up` streaming slice transfers.
//!
//! - **Inputs**: remote probe OS, peer IP address, `ACCORD_SLICE_UPLOAD_PACING` env override,
//!   and optional `&TcpStream` handles.
//! - **Outputs**: [`SliceUploadPacing`] profile (`usb_ncm_safe` vs `lan_fast`) and RAII
//!   guards restoring `SO_SNDBUF` and socket timeouts after bulk transfers or `Ping` barriers.
//! - **Invariants**: socket option overrides and route detection are strictly best-effort and
//!   never fail an upload; original socket timeouts and `SO_SNDBUF` are always restored on drop.

use accord_wire::MAX_SLICE_CHUNK_BYTES;
use std::io::{Read, Write};
use std::net::{IpAddr, TcpStream};
use std::time::Duration;

/// Temporary read/write timeout applied around mid-upload `WireOp::Ping` flow-control barriers.
pub(crate) const PING_BARRIER_TIMEOUT: Duration = Duration::from_secs(15);

/// Streaming upload pacing parameters controlling chunk size, `SO_SNDBUF`, rate cap, and
/// `WireOp::Ping` backpressure barriers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SliceUploadPacing {
    pub chunk_bytes: usize,
    pub sndbuf_bytes: Option<i32>,
    pub max_bytes_per_sec: Option<u64>,
    pub ping_barrier_bytes: Option<u64>,
}

impl SliceUploadPacing {
    /// Conservative profile preventing Windows USB/NCM/RNDIS host-controller buffer starvation
    /// and stalled bulk transfers to iOS/iPadOS/Android USB Ethernet peers.
    pub(crate) const fn usb_ncm_safe() -> Self {
        Self {
            chunk_bytes: 256 * 1024,
            sndbuf_bytes: Some(64 * 1024),
            max_bytes_per_sec: Some(145 * 1024 * 1024),
            ping_barrier_bytes: Some(32 * 1024 * 1024),
        }
    }

    /// Full-speed LAN profile using 4 MiB chunks with periodic 128 MiB `Ping` barriers.
    pub(crate) const fn lan_fast() -> Self {
        Self {
            chunk_bytes: MAX_SLICE_CHUNK_BYTES,
            sndbuf_bytes: None,
            max_bytes_per_sec: None,
            ping_barrier_bytes: Some(128 * 1024 * 1024),
        }
    }

    /// Short human-readable profile name (`"usb_ncm_safe"` or `"lan_fast"`).
    pub(crate) const fn profile_name(&self) -> &'static str {
        if self.max_bytes_per_sec.is_some() {
            "usb_ncm_safe"
        } else {
            "lan_fast"
        }
    }
}

/// Return the normalized `ACCORD_SLICE_UPLOAD_PACING` policy label (`"on"`, `"off"`, or `"auto"`).
pub(crate) fn describe_upload_pacing_policy() -> &'static str {
    let env_val = std::env::var("ACCORD_SLICE_UPLOAD_PACING").ok();
    match normalized_pacing_mode(env_val.as_deref()).as_deref() {
        Some("on") => "on",
        Some("off") => "off",
        _ => "auto",
    }
}

/// Optional `TcpStream` accessor so streaming upload helpers stay generic over `Read + Write`
/// (for unit tests) while applying `SO_SNDBUF` and `Ping` barrier timeouts on live TCP sockets.
pub(crate) trait UploadStreamExt: Read + Write {
    fn as_upload_tcp(&self) -> Option<&TcpStream> {
        None
    }
}

impl UploadStreamExt for TcpStream {
    fn as_upload_tcp(&self) -> Option<&TcpStream> {
        Some(self)
    }
}

/// Select `usb_ncm_safe()` vs `lan_fast()` according to `ACCORD_SLICE_UPLOAD_PACING` and
/// (on Windows) whether the peer route traverses a USB CDC-NCM/RNDIS/tethering adapter.
pub(crate) fn select_slice_upload_pacing(
    remote_os: Option<&str>,
    peer_ip: Option<IpAddr>,
) -> SliceUploadPacing {
    let env_val = std::env::var("ACCORD_SLICE_UPLOAD_PACING").ok();
    let mode = normalized_pacing_mode(env_val.as_deref());
    if !cfg!(windows) || mode.as_deref() == Some("off") {
        return SliceUploadPacing::lan_fast();
    }
    if mode.as_deref() == Some("on") {
        return SliceUploadPacing::usb_ncm_safe();
    }
    select_slice_upload_pacing_with(
        cfg!(windows),
        env_val.as_deref(),
        remote_os,
        peer_ip.is_some_and(peer_route_uses_usb_ncm_interface),
    )
}

fn normalized_pacing_mode(env_override: Option<&str>) -> Option<String> {
    env_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
}

pub(crate) fn select_slice_upload_pacing_with(
    is_windows_host: bool,
    env_override: Option<&str>,
    _remote_os: Option<&str>,
    route_is_usb_ncm: bool,
) -> SliceUploadPacing {
    let mode = normalized_pacing_mode(env_override);
    if mode.as_deref() == Some("off") || !is_windows_host {
        return SliceUploadPacing::lan_fast();
    }
    if mode.as_deref() == Some("on") || route_is_usb_ncm {
        SliceUploadPacing::usb_ncm_safe()
    } else {
        SliceUploadPacing::lan_fast()
    }
}

pub(crate) fn interface_label_looks_usb_ncm(label: &str) -> bool {
    let lower = label.to_ascii_lowercase();
    if lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| tok == "ncm")
    {
        return true;
    }
    [
        "usbncm",
        "rndis",
        "remote ndis",
        "apple mobile device",
        "usb tether",
        "usb_tether",
        "usb-tether",
        "tethering",
        "cdc-ecm",
        "cdc_ecm",
        "cdc ecm",
        "usb ecm",
        "iphone",
        "ipad",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

#[cfg(windows)]
fn peer_route_uses_usb_ncm_interface(peer_ip: IpAddr) -> bool {
    use std::ffi::c_void;

    if peer_ip.is_loopback() {
        return false;
    }

    #[repr(C)]
    struct MibIfRow {
        wsz_name: [u16; 256],
        dw_index: u32,
        dw_type: u32,
        dw_mtu: u32,
        dw_speed: u32,
        dw_phys_addr_len: u32,
        b_phys_addr: [u8; 8],
        dw_admin_status: u32,
        dw_oper_status: u32,
        dw_last_change: u32,
        dw_in_octets: u32,
        dw_in_ucast_pkts: u32,
        dw_in_nucast_pkts: u32,
        dw_in_discards: u32,
        dw_in_errors: u32,
        dw_in_unknown_protos: u32,
        dw_out_octets: u32,
        dw_out_ucast_pkts: u32,
        dw_out_nucast_pkts: u32,
        dw_out_discards: u32,
        dw_out_errors: u32,
        dw_out_qlen: u32,
        dw_descr_len: u32,
        b_descr: [u8; 256],
    }

    #[repr(C)]
    struct SockAddrIn6 {
        sin6_family: u16,
        sin6_port: u16,
        sin6_flowinfo: u32,
        sin6_addr: [u8; 16],
        sin6_scope_id: u32,
    }

    #[link(name = "iphlpapi")]
    unsafe extern "system" {
        fn GetBestInterface(dw_dest_addr: u32, pdw_best_if_index: *mut u32) -> u32;
        fn GetBestInterfaceEx(p_dest_addr: *const c_void, pdw_best_if_index: *mut u32) -> u32;
        fn GetIfEntry(p_if_row: *mut MibIfRow) -> u32;
        fn ConvertInterfaceIndexToLuid(interface_index: u32, interface_luid: *mut u64) -> u32;
        fn ConvertInterfaceLuidToAlias(
            interface_luid: *const u64,
            interface_alias: *mut u16,
            length: usize,
        ) -> u32;
    }

    let mut if_index: u32 = 0;
    let route_rc = match peer_ip {
        IpAddr::V4(v4) => {
            let dest = u32::from_ne_bytes(v4.octets());
            // SAFETY: `if_index` is a valid stack `u32`.
            unsafe { GetBestInterface(dest, &mut if_index) }
        }
        IpAddr::V6(v6) => {
            let sa6 = SockAddrIn6 {
                sin6_family: 23, // AF_INET6
                sin6_port: 0,
                sin6_flowinfo: 0,
                sin6_addr: v6.octets(),
                sin6_scope_id: 0,
            };
            // SAFETY: `sa6` and `if_index` are valid stack structs.
            unsafe { GetBestInterfaceEx(&sa6 as *const SockAddrIn6 as *const c_void, &mut if_index) }
        }
    };
    if route_rc != 0 || if_index == 0 {
        return false;
    }

    // Check adapter description (`MIB_IFROW.bDescr`).
    // SAFETY: zero-initialized POD `MibIfRow` with `dw_index` populated.
    let mut row: MibIfRow = unsafe { std::mem::zeroed() };
    row.dw_index = if_index;
    if unsafe { GetIfEntry(&mut row) } == 0 {
        let len = (row.dw_descr_len as usize).min(row.b_descr.len());
        let descr = String::from_utf8_lossy(&row.b_descr[..len]);
        if interface_label_looks_usb_ncm(&descr) {
            return true;
        }
    }

    // Check friendly interface alias (e.g. "Apple Mobile Device Ethernet" / "USB NCM").
    let mut luid: u64 = 0;
    if unsafe { ConvertInterfaceIndexToLuid(if_index, &mut luid) } == 0 {
        let mut alias = [0u16; 257];
        if unsafe { ConvertInterfaceLuidToAlias(&luid, alias.as_mut_ptr(), alias.len()) } == 0 {
            let nul = alias.iter().position(|&c| c == 0).unwrap_or(alias.len());
            let name = String::from_utf16_lossy(&alias[..nul]);
            if interface_label_looks_usb_ncm(&name) {
                return true;
            }
        }
    }
    false
}

#[cfg(not(windows))]
fn peer_route_uses_usb_ncm_interface(_peer_ip: IpAddr) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pacing_selection_honors_env_override_mobile_os_and_usb_route() {
        let usb = SliceUploadPacing::usb_ncm_safe();
        let lan = SliceUploadPacing::lan_fast();

        assert_eq!(usb.chunk_bytes, 256 * 1024);
        assert_eq!(usb.sndbuf_bytes, Some(64 * 1024));
        assert_eq!(usb.max_bytes_per_sec, Some(145 * 1024 * 1024));
        assert_eq!(usb.ping_barrier_bytes, Some(32 * 1024 * 1024));
        assert_eq!(lan.chunk_bytes, MAX_SLICE_CHUNK_BYTES);
        assert_eq!(lan.sndbuf_bytes, None);
        assert_eq!(lan.max_bytes_per_sec, None);
        assert_eq!(lan.ping_barrier_bytes, Some(128 * 1024 * 1024));

        // Explicit "off" always forces lan_fast even on Windows + iOS + USB route.
        assert_eq!(select_slice_upload_pacing_with(true, Some("off"), Some("ios"), true), lan);
        assert_eq!(select_slice_upload_pacing_with(true, Some("OFF"), Some("android"), true), lan);

        // Windows + "on" forces usb_ncm_safe even for desktop Linux LAN peer.
        assert_eq!(select_slice_upload_pacing_with(true, Some("on"), Some("linux"), false), usb);

        // Windows auto selects usb_ncm_safe only when the peer route uses a USB NCM/RNDIS/tethering
        // adapter; mobile OS peers over Wi-Fi or LAN are not clamped solely by OS name.
        assert_eq!(select_slice_upload_pacing_with(true, None, Some("ios"), false), lan);
        assert_eq!(select_slice_upload_pacing_with(true, None, Some("iPadOS"), false), lan);
        assert_eq!(select_slice_upload_pacing_with(true, None, Some("android"), false), lan);
        assert_eq!(select_slice_upload_pacing_with(true, None, Some("ios"), true), usb);
        assert_eq!(select_slice_upload_pacing_with(true, None, Some("android"), true), usb);
        assert_eq!(select_slice_upload_pacing_with(true, None, Some("linux"), true), usb);
        assert_eq!(select_slice_upload_pacing_with(true, None, Some("linux"), false), lan);

        // Non-Windows host uses lan_fast.
        assert_eq!(select_slice_upload_pacing_with(false, None, Some("ios"), true), lan);

        // Interface label matching: tethering/NCM/RNDIS adapters are clamped.
        assert!(interface_label_looks_usb_ncm("Apple Mobile Device Ethernet"));
        assert!(interface_label_looks_usb_ncm("Apple Mobile Device Ethernet #2"));
        assert!(interface_label_looks_usb_ncm("Remote NDIS Compatible Device"));
        assert!(interface_label_looks_usb_ncm("Remote NDIS based Internet Sharing Device"));
        assert!(interface_label_looks_usb_ncm("USB NCM Host Device"));
        assert!(interface_label_looks_usb_ncm("USB CDC-NCM Ethernet"));
        assert!(interface_label_looks_usb_ncm("UsbNcm Device"));
        assert!(interface_label_looks_usb_ncm("Android USB Tethering"));

        // Standard USB-C Ethernet, Apple wired NICs, and Wi-Fi adapters are not clamped.
        assert!(!interface_label_looks_usb_ncm("Intel(R) Ethernet Controller I225-V"));
        assert!(!interface_label_looks_usb_ncm("Realtek USB 2.5GbE Family Controller"));
        assert!(!interface_label_looks_usb_ncm("ASIX AX88179A USB 3.2 Gen1 to Gigabit Ethernet"));
        assert!(!interface_label_looks_usb_ncm("Apple USB Ethernet Adapter"));
        assert!(!interface_label_looks_usb_ncm("TP-Link Archer USB Wi-Fi Adapter"));
        assert!(!interface_label_looks_usb_ncm("Intel(R) Wi-Fi 6E AX211 160MHz"));
    }
}
