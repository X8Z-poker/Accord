//! Thin CLI facade re-exporting `accord-probe`'s multi-vendor OS, CPU, GPU, disk, peer, and
//! trusted-plugin hardware probe.

#[allow(unused_imports)]
pub use accord_probe::{
    CpuGenId, CpuInfo, CpuVendor, DiskSpaceReport, GpuDeviceReport, GpuGenId, GpuVendor,
    LocalProbeReport, OsKind, PeerReachability, ProbeOptions, ProbeProvider, RawEngineProbe,
    RawProbeDevice, SystemProbeProvider, merge_raw_probes, probe_disk_space, probe_engine_raw,
    probe_os_page_bytes, probe_system_memory, probe_tcp_peer, run_local_probe,
    run_local_probe_with_options,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    #[test]
    fn probes_local_memory_disk_and_loopback_peer_or_errors_explicitly_if_unsupported() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();

        let report = run_local_probe(&[], &[addr], Duration::from_millis(500)).unwrap();
        assert!(report.cpu_threads >= 1);
        assert!(report.ram_total_bytes > 0);
        assert!(!report.disks.is_empty());
        assert_eq!(report.peers.len(), 1);
        assert!(report.peers[0].reachable);

        let bogus = PathBuf::from("nonexistent_accord_probe_dir_xyz_999999");
        assert!(run_local_probe(&[bogus], &[], Duration::from_millis(100)).is_err());
    }

    #[test]
    fn validates_linux_meminfo_overflow_and_windows_unc_normalization() {
        let ok = accord_probe::parse_linux_meminfo(
            "MemTotal:       16384 kB\nMemAvailable:    8192 kB\n",
        )
        .unwrap();
        assert_eq!(ok, (16384 * 1024, 8192 * 1024));

        assert!(accord_probe::parse_linux_meminfo("MemTotal: 16384 kB\n").is_err());
        let huge = format!("MemTotal: {} kB\nMemAvailable: 1 kB\n", u64::MAX);
        assert!(accord_probe::parse_linux_meminfo(&huge).is_err());

        let unc = accord_probe::normalize_windows_disk_path(Path::new(r"\\server\share")).unwrap();
        let decoded = String::from_utf16(&unc[..unc.len() - 1]).unwrap();
        assert_eq!(decoded, r"\\server\share\");
    }
}
