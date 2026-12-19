//! Read-only multi-vendor hardware, OS page, CPU, GPU, disk, TCP peer, and plugin probe for Accord.
//!
//! Pure MIT crate with zero heavy external dependencies:
//! - Direct OS ABIs (`GlobalMemoryStatusEx` / `GetDiskFreeSpaceExW` / `GetSystemInfo` / `dxgi.dll`
//!   on Windows; `/proc/meminfo` / `statvfs` / `/sys/class/drm` on Linux; `sysctl` / `statvfs` on
//!   macOS).
//! - Deterministic 3-tier CPU/GPU generation IDs preserving unknown strings verbatim as `Unknown(String)`.
//! - Engine raw probe merge (`--accord-probe` `schema_version: 1`) and trusted-directory-only
//!   `accord-probe-*` external plugin execution (5s timeout, 1 MiB stdout cap).

pub mod cpu;
pub mod dxgi_win;
pub mod gpu;
pub mod os_mem_disk;
pub mod plugins;
pub mod types;

pub use cpu::{classify_cpu_gen, estimate_cpu_ram_bw_bps, probe_cpu_info, probe_os_page_bytes};
pub use dxgi_win::{DxgiAdapterObservation, DxgiResolvedMemory, is_skipped_dxgi_adapter, resolve_dxgi_memory};
pub use gpu::{
    assign_canonical_unit_ids, build_ios_metal_gpu_report, classify_gpu_gen,
    classify_nvidia_compute_cap, estimate_gpu_bw_bps, parse_linux_drm_device_dir,
    parse_nvidia_smi_csv, probe_os_gpus, resolve_macos_wired_limit_bytes,
};
pub use os_mem_disk::{
    clamp_ios_available_memory, ios_entitlement_suspected_missing, normalize_windows_disk_path,
    parse_linux_meminfo, parse_macos_vm_stat, probe_disk_space, probe_system_memory,
};
pub use plugins::{
    DEFAULT_PROBE_PLUGIN_TIMEOUT, MAX_PROBE_STDOUT_BYTES, backend_priority,
    default_trusted_plugin_dir, merge_raw_probes, parse_raw_engine_probe, probe_engine_raw,
    run_bounded_probe_command, run_trusted_probe_plugins,
};
pub use types::{
    CpuGenId, CpuInfo, CpuVendor, DiskSpaceReport, GpuDeviceReport, GpuGenId, GpuVendor,
    LocalProbeReport, OsKind, PeerReachability, RAW_PROBE_SCHEMA_VERSION, RawEngineProbe,
    RawProbeDevice,
};

use anyhow::{Context, Result};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Options controlling optional engine `--accord-probe` merge and trusted plugin directory scan.
#[derive(Clone, Debug, Default)]
pub struct ProbeOptions {
    pub engine_bin: Option<PathBuf>,
    pub trusted_plugin_dir: Option<PathBuf>,
    pub plugin_timeout: Option<Duration>,
    pub disable_plugins: bool,
    pub extra_raw_probes: Vec<RawEngineProbe>,
}

/// Extensible hardware probe provider abstraction for testing and platform adapters.
pub trait ProbeProvider {
    fn probe_local(
        &self,
        disk_paths: &[PathBuf],
        peer_addrs: &[String],
        peer_timeout: Duration,
        opts: &ProbeOptions,
    ) -> Result<LocalProbeReport>;
}

/// Default OS + engine + trusted-plugin hardware probe provider.
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemProbeProvider;

impl ProbeProvider for SystemProbeProvider {
    fn probe_local(
        &self,
        disk_paths: &[PathBuf],
        peer_addrs: &[String],
        peer_timeout: Duration,
        opts: &ProbeOptions,
    ) -> Result<LocalProbeReport> {
        run_local_probe_with_options(disk_paths, peer_addrs, peer_timeout, opts)
    }
}

/// Probe local RAM, requested disk paths, multi-vendor GPUs, CPU/OS info, and optional TCP peers.
pub fn run_local_probe(
    disk_paths: &[PathBuf],
    peer_addrs: &[String],
    peer_timeout: Duration,
) -> Result<LocalProbeReport> {
    run_local_probe_with_options(disk_paths, peer_addrs, peer_timeout, &ProbeOptions::default())
}

/// Same as [`run_local_probe`] with explicit engine binary and trusted plugin directory options.
pub fn run_local_probe_with_options(
    disk_paths: &[PathBuf],
    peer_addrs: &[String],
    peer_timeout: Duration,
    opts: &ProbeOptions,
) -> Result<LocalProbeReport> {
    let (ram_total_bytes, ram_free_bytes) =
        probe_system_memory().context("failed to probe local system memory")?;
    let os_page_bytes = probe_os_page_bytes();
    let cpu = probe_cpu_info();
    let cpu_threads = cpu.logical_cores.max(1);

    let effective_paths: Vec<PathBuf> = if disk_paths.is_empty() {
        vec![std::env::current_dir().context("failed to resolve current directory")?]
    } else {
        disk_paths.to_vec()
    };

    let mut disks = Vec::with_capacity(effective_paths.len());
    for p in &effective_paths {
        let (total_bytes, free_bytes) = probe_disk_space(p)
            .with_context(|| format!("failed to probe disk space for {}", p.display()))?;
        disks.push(DiskSpaceReport {
            path: p.display().to_string(),
            total_bytes,
            free_bytes,
        });
    }

    let gpus = probe_os_gpus(ram_total_bytes, ram_free_bytes);
    let peers = peer_addrs
        .iter()
        .map(|addr| probe_tcp_peer(addr, peer_timeout))
        .collect();

    let mut report = LocalProbeReport {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu_threads,
        os_page_bytes,
        cpu: Some(cpu),
        ram_total_bytes,
        ram_free_bytes,
        disks,
        gpus,
        peers,
    };

    let plugin_timeout = opts.plugin_timeout.unwrap_or(DEFAULT_PROBE_PLUGIN_TIMEOUT);
    let mut raw_probes = Vec::new();
    if let Some(ref engine_bin) = opts.engine_bin
        && let Ok(raw) = probe_engine_raw(engine_bin, plugin_timeout)
    {
        raw_probes.push(raw);
    }
    if !opts.disable_plugins {
        let dir = opts
            .trusted_plugin_dir
            .clone()
            .or_else(default_trusted_plugin_dir);
        if let Some(ref d) = dir
            && Path::new(d).is_dir()
        {
            raw_probes.extend(run_trusted_probe_plugins(d, plugin_timeout));
        }
    }
    raw_probes.extend(opts.extra_raw_probes.iter().cloned());
    if !raw_probes.is_empty() {
        merge_raw_probes(&mut report, &raw_probes);
    }

    Ok(report)
}

/// Check TCP connectivity to a peer `host:port` within one peer-wide `timeout` deadline.
pub fn probe_tcp_peer(address: &str, timeout: Duration) -> PeerReachability {
    let start = Instant::now();
    let deadline = start + timeout;
    let addrs = match address.to_socket_addrs() {
        Ok(iter) => iter.collect::<Vec<_>>(),
        Err(err) => {
            return PeerReachability {
                address: address.to_string(),
                reachable: false,
                latency_ms: None,
                error: Some(format!("address resolution failed: {err}")),
            };
        }
    };
    if addrs.is_empty() {
        return PeerReachability {
            address: address.to_string(),
            reachable: false,
            latency_ms: None,
            error: Some("no socket addresses resolved".to_string()),
        };
    }

    let mut last_err = String::from("peer connect deadline exceeded");
    for sock in addrs {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let remaining = deadline.saturating_duration_since(now);
        match TcpStream::connect_timeout(&sock, remaining) {
            Ok(_) => {
                return PeerReachability {
                    address: address.to_string(),
                    reachable: true,
                    latency_ms: Some(start.elapsed().as_millis() as u64),
                    error: None,
                };
            }
            Err(err) => last_err = err.to_string(),
        }
    }

    PeerReachability {
        address: address.to_string(),
        reachable: false,
        latency_ms: None,
        error: Some(last_err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    #[test]
    fn probes_local_memory_page_cpu_disk_and_loopback_peer() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();

        let provider = SystemProbeProvider;
        let report = provider
            .probe_local(
                &[],
                &[addr],
                Duration::from_millis(500),
                &ProbeOptions {
                    disable_plugins: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(report.cpu_threads >= 1);
        assert!(matches!(report.os_page_bytes, 4096 | 16384 | 65536));
        assert!(report.cpu.is_some());
        assert!(report.ram_total_bytes > 0);
        assert!(!report.disks.is_empty());
        assert_eq!(report.peers.len(), 1);
        assert!(report.peers[0].reachable);

        let bogus = PathBuf::from("nonexistent_accord_probe_dir_xyz_999999");
        assert!(run_local_probe(&[bogus], &[], Duration::from_millis(100)).is_err());
    }

    #[test]
    fn generation_ids_preserve_unknown_strings_verbatim_and_3_tier_fallback() {
        let unk_cpu: CpuGenId = serde_json::from_str("\"future_cpu_2030\"").unwrap();
        assert_eq!(unk_cpu, CpuGenId::Unknown("future_cpu_2030".into()));
        assert_eq!(serde_json::to_string(&unk_cpu).unwrap(), "\"future_cpu_2030\"");

        let unk_gpu: GpuGenId = serde_json::from_str("\"amd_rdna9_hyper\"").unwrap();
        assert_eq!(unk_gpu, GpuGenId::Unknown("amd_rdna9_hyper".into()));
        assert_eq!(serde_json::to_string(&unk_gpu).unwrap(), "\"amd_rdna9_hyper\"");

        for (raw, expected) in [
            ("amd_rdna1", GpuGenId::AmdRdna1),
            ("amd_vega20", GpuGenId::AmdVega20),
            ("qualcomm_hexagon", GpuGenId::QualcommHexagon),
        ] {
            let parsed: GpuGenId = serde_json::from_str(&format!("\"{raw}\"")).unwrap();
            assert_eq!(parsed, expected);
            assert_eq!(parsed.as_str(), raw);
        }

        // 3-tier deterministic CPU classification (Tier 1 exact, Tier 2 vendor default, Tier 3 generic)
        assert_eq!(
            classify_cpu_gen(CpuVendor::Intel, "14th Gen Intel(R) Core(TM) i5-14600K", Some((6, 0xB7)), OsKind::Windows, 4096),
            CpuGenId::IntelHybrid12_14
        );
        assert_eq!(
            classify_cpu_gen(CpuVendor::Intel, "Intel Mystery Future Chip", Some((6, 0xFF)), OsKind::Windows, 4096),
            CpuGenId::IntelDefault
        );
        assert_eq!(
            classify_cpu_gen(CpuVendor::Unknown, "???", None, OsKind::Unknown, 4096),
            CpuGenId::CpuGeneric
        );

        // NVIDIA compute_cap -> GpuGenId
        assert_eq!(classify_nvidia_compute_cap("8.9"), GpuGenId::NvidiaAda);
        assert_eq!(classify_nvidia_compute_cap("12.0"), GpuGenId::NvidiaBlackwell);
        assert_eq!(classify_nvidia_compute_cap("99.1"), GpuGenId::NvidiaDefault);

        // Mobile OS variants (Android / iOS / iPadOS) round-trip and classify ARM generations cleanly.
        assert_eq!(OsKind::from_str_lossy("android"), OsKind::Android);
        assert_eq!(OsKind::from_str_lossy("ANDROID"), OsKind::Android);
        assert_eq!(OsKind::Android.as_str(), "android");
        assert_eq!(
            serde_json::from_str::<OsKind>(&serde_json::to_string(&OsKind::Android).unwrap()).unwrap(),
            OsKind::Android
        );
        assert_eq!(OsKind::from_str_lossy("ios"), OsKind::Ios);
        assert_eq!(OsKind::from_str_lossy("iPadOS"), OsKind::Ios);
        assert_eq!(OsKind::Ios.as_str(), "ios");
        assert_eq!(
            serde_json::from_str::<OsKind>(&serde_json::to_string(&OsKind::Ios).unwrap()).unwrap(),
            OsKind::Ios
        );
        assert_eq!(
            classify_cpu_gen(CpuVendor::Arm, "SM8735", None, OsKind::Android, 16384),
            CpuGenId::ArmMobile16k
        );
        assert_eq!(
            classify_cpu_gen(CpuVendor::Arm, "SM8735", None, OsKind::Android, 4096),
            CpuGenId::ArmDefault
        );
        assert_eq!(
            classify_cpu_gen(CpuVendor::Apple, "", None, OsKind::Ios, 16384),
            CpuGenId::ArmApple16k
        );
    }

    #[test]
    fn dxgi_uma_and_linux_drm_apu_and_macos_wired_limit_follow_exact_os_rules() {
        // 1. Windows DXGI: skip software/remote & Microsoft Basic Render Driver
        assert!(is_skipped_dxgi_adapter(0x1414, 0x008C, 0));
        assert!(is_skipped_dxgi_adapter(0x1002, 0x1638, 2));
        assert!(!is_skipped_dxgi_adapter(0x1002, 0x1638, 0));

        // DXGI UMA: non_local_budget == Some(0) => unified, NEVER sums LOCAL + NON_LOCAL
        let apu_obs = DxgiAdapterObservation {
            adapter_index: 0,
            name: "AMD Radeon(TM) Graphics".into(),
            vendor_id: 0x1002,
            device_id: 0x1638,
            luid_low: 1,
            luid_high: 0,
            flags: 0,
            dedicated_video_memory: 512 * MIB,
            shared_system_memory: 16 * GIB,
            local_budget: Some(15 * GIB),
            local_usage: Some(3 * GIB),
            non_local_budget: Some(0),
        };
        let mem = resolve_dxgi_memory(&apu_obs, 20 * GIB);
        assert!(mem.is_unified_memory);
        assert_eq!(mem.total_bytes, 15 * GIB);
        assert_eq!(mem.free_bytes, 12 * GIB);

        // 2. Linux DRM AMD APU: NEVER sum vram_total + gtt_total; use max() bounded by MemAvailable
        let dir = std::env::temp_dir().join(format!("accord_drm_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("vendor"), "0x1002\n").unwrap();
        std::fs::write(dir.join("device"), "0x1638\n").unwrap();
        std::fs::write(dir.join("uevent"), "PCI_SLOT_NAME=0000:04:00.0\n").unwrap();
        std::fs::write(dir.join("mem_info_vram_total"), format!("{}\n", 2 * GIB)).unwrap();
        std::fs::write(dir.join("mem_info_vram_used"), format!("{}\n", 512 * MIB)).unwrap();
        std::fs::write(dir.join("mem_info_gtt_total"), format!("{}\n", 16 * GIB)).unwrap();
        std::fs::write(dir.join("mem_info_gtt_used"), format!("{}\n", 2 * GIB)).unwrap();

        let drm_rep = parse_linux_drm_device_dir("card0", &dir, 0, 10 * GIB).unwrap();
        assert!(drm_rep.is_unified_memory);
        assert_eq!(drm_rep.vram_total_bytes, 16 * GIB);
        assert_eq!(drm_rep.vram_free_bytes, 10 * GIB);
        assert_eq!(drm_rep.gen_id, GpuGenId::AmdDefault);
        let _ = std::fs::remove_dir_all(&dir);

        // 3. macOS wired_limit_mb == 0 uses OS heuristic (2/3 <= 32 GiB, 3/4 > 32 GiB)
        assert_eq!(resolve_macos_wired_limit_bytes(24 * GIB, 0), 16 * GIB);
        assert_eq!(resolve_macos_wired_limit_bytes(64 * GIB, 0), 48 * GIB);
        assert_eq!(resolve_macos_wired_limit_bytes(64 * GIB, 40_960), 40 * GIB);
    }

    #[test]
    fn merges_raw_engine_probe_and_runs_trusted_plugin_dir_only() {
        let raw_json = br#"{
            "schema_version": 1,
            "os": "windows",
            "os_page_bytes": 4096,
            "cpu": {
                "vendor": "intel",
                "gen_id": "intel_hybrid_12_14",
                "raw_brand": "Mock Desktop CPU",
                "logical_cores": 16,
                "has_avx2": true,
                "has_avx512": false,
                "has_sha_ni": true
            },
            "devices": [{
                "adapter_id": "cuda:0",
                "backend": "cuda",
                "device_index": 0,
                "vendor": "nvidia",
                "gen_id": "nvidia_ada",
                "name": "Mock Discrete GPU",
                "is_unified_memory": false,
                "total_bytes": 17179869184,
                "free_bytes": 15000000000,
                "est_bw_bps": 500000000000,
                "has_dp4": true,
                "subgroup_size": 32
            }]
        }"#;
        let parsed = parse_raw_engine_probe(raw_json).unwrap();
        let mut rep = LocalProbeReport {
            os: "windows".into(),
            arch: "x86_64".into(),
            cpu_threads: 20,
            os_page_bytes: 4096,
            cpu: None,
            ram_total_bytes: 64 * GIB,
            ram_free_bytes: 40 * GIB,
            disks: vec![],
            gpus: vec![],
            peers: vec![],
        };
        merge_raw_probes(&mut rep, &[parsed]);
        assert_eq!(rep.gpus.len(), 1);
        assert_eq!(rep.gpus[0].id, "gpu1");
        assert_eq!(rep.gpus[0].adapter_id, "cuda:0");
        assert_eq!(rep.gpus[0].backend, "cuda");
        assert_eq!(rep.gpus[0].est_bw_bps, 500_000_000_000);

        // Bad schema_version rejected
        assert!(parse_raw_engine_probe(br#"{"schema_version":99}"#).is_err());

        // Linux meminfo & UNC helper validation
        let ok = parse_linux_meminfo("MemTotal: 16384 kB\nMemAvailable: 8192 kB\n").unwrap();
        assert_eq!(ok, (16384 * 1024, 8192 * 1024));
        assert!(parse_linux_meminfo("MemTotal: 16384 kB\n").is_err());
        let unc = normalize_windows_disk_path(Path::new(r"\\server\share")).unwrap();
        assert_eq!(String::from_utf16(&unc[..unc.len() - 1]).unwrap(), r"\\server\share\");

        // Trusted plugin directory executes only `accord-probe-*` executables inside that directory.
        let pdir = std::env::temp_dir().join(format!("accord_probe_plug_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&pdir);
        std::fs::create_dir_all(&pdir).unwrap();
        let payload = r#"{"schema_version":1,"os":"windows","os_page_bytes":4096,"cpu":{"vendor":"amd","gen_id":"amd_zen4_5","raw_brand":"Ryzen","logical_cores":16},"devices":[{"adapter_id":"vulkan:0","backend":"vulkan","device_index":0,"vendor":"amd","gen_id":"amd_rdna3","name":"Mock RDNA3","is_unified_memory":false,"total_bytes":17179869184,"free_bytes":16106127360,"est_bw_bps":576000000000,"has_dp4":true,"subgroup_size":32}]}"#;
        let json_file = pdir.join("payload.json");
        std::fs::write(&json_file, payload).unwrap();
        #[cfg(windows)]
        {
            let ok_plug = pdir.join("accord-probe-mock.cmd");
            std::fs::write(&ok_plug, format!("@echo off\r\ntype \"{}\"\r\n", json_file.display())).unwrap();
            let ignored = pdir.join("other-tool.cmd");
            std::fs::write(&ignored, format!("@echo off\r\ntype \"{}\"\r\n", json_file.display())).unwrap();
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let ok_plug = pdir.join("accord-probe-mock");
            std::fs::write(&ok_plug, format!("#!/bin/sh\ncat \"{}\"\n", json_file.display())).unwrap();
            std::fs::set_permissions(&ok_plug, std::fs::Permissions::from_mode(0o700)).unwrap();
            let ignored = pdir.join("other-tool");
            std::fs::write(&ignored, format!("#!/bin/sh\ncat \"{}\"\n", json_file.display())).unwrap();
            std::fs::set_permissions(&ignored, std::fs::Permissions::from_mode(0o700)).unwrap();
        }
        let found = run_trusted_probe_plugins(&pdir, Duration::from_secs(5));
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].devices[0].name, "Mock RDNA3");
        let _ = std::fs::remove_dir_all(&pdir);
    }

    #[test]
    fn ios_memory_clamp_and_entitlement_heuristic_match_contract_boundaries() {
        // <= 10 GiB devices (6 GiB, 8 GiB, exact 10 GiB boundary) use 74% cap.
        let six_gib = 6 * GIB;
        let cap_6 = ((u128::from(six_gib) * 74) / 100) as u64;
        assert_eq!(clamp_ios_available_memory(six_gib, 0), six_gib / 2);
        assert_eq!(clamp_ios_available_memory(six_gib, 3 * GIB), 3 * GIB);
        assert_eq!(clamp_ios_available_memory(six_gib, 5 * GIB), cap_6);

        let eight_gib = 8 * GIB;
        let cap_8 = ((u128::from(eight_gib) * 74) / 100) as u64;
        assert_eq!(clamp_ios_available_memory(eight_gib, 0), 4 * GIB);
        assert_eq!(clamp_ios_available_memory(eight_gib, 5 * GIB), 5 * GIB);
        assert_eq!(clamp_ios_available_memory(eight_gib, 7 * GIB), cap_8);

        let ten_gib = 10 * GIB;
        let cap_10 = ((u128::from(ten_gib) * 74) / 100) as u64;
        assert_eq!(clamp_ios_available_memory(ten_gib, ten_gib), cap_10);

        // > 10 GiB devices (10 GiB + 1 byte, 12 GiB, 16 GiB) use 88% cap.
        let just_over_ten = ten_gib + 1;
        let cap_over_10 = ((u128::from(just_over_ten) * 88) / 100) as u64;
        assert_eq!(clamp_ios_available_memory(just_over_ten, just_over_ten), cap_over_10);

        let sixteen_gib = 16 * GIB;
        let cap_16 = ((u128::from(sixteen_gib) * 88) / 100) as u64;
        assert_eq!(clamp_ios_available_memory(sixteen_gib, 0), 8 * GIB);
        assert_eq!(clamp_ios_available_memory(sixteen_gib, 12 * GIB), 12 * GIB);
        assert_eq!(clamp_ios_available_memory(sixteen_gib, 15 * GIB), cap_16);

        // Extreme / zero inputs do not overflow or panic.
        assert_eq!(clamp_ios_available_memory(0, 0), 0);
        assert_eq!(clamp_ios_available_memory(0, 1024), 0);
        assert!(clamp_ios_available_memory(u64::MAX, u64::MAX) < u64::MAX);

        // Entitlement missing heuristic: total >= 7 GiB && 0 < proc_avail < 3.5 GiB (3584 MiB).
        let threshold_3_5_gib = 3584 * MIB;
        assert!(!ios_entitlement_suspected_missing(6 * GIB, 2 * GIB));
        assert!(!ios_entitlement_suspected_missing(7 * GIB - 1, 2 * GIB));
        assert!(!ios_entitlement_suspected_missing(7 * GIB, 0));
        assert!(ios_entitlement_suspected_missing(7 * GIB, 1));
        assert!(ios_entitlement_suspected_missing(8 * GIB, threshold_3_5_gib - 1));
        assert!(!ios_entitlement_suspected_missing(8 * GIB, threshold_3_5_gib));
        assert!(!ios_entitlement_suspected_missing(16 * GIB, 12 * GIB));
        assert!(ios_entitlement_suspected_missing(16 * GIB, 3 * GIB));
    }

    #[test]
    fn probe_options_extra_raw_probes_defaults_empty_and_merges_into_local_report() {
        let defaults = ProbeOptions::default();
        assert!(defaults.extra_raw_probes.is_empty());

        let raw_metal = parse_raw_engine_probe(br#"{
            "schema_version": 1,
            "os": "ios",
            "os_page_bytes": 16384,
            "devices": [{
                "adapter_id": "metal:99",
                "backend": "metal",
                "device_index": 99,
                "vendor": "apple",
                "gen_id": "apple_metal",
                "name": "Mock In-Process Apple Metal GPU",
                "is_unified_memory": true,
                "total_bytes": 6356551598,
                "free_bytes": 5368709120,
                "est_bw_bps": 100000000000,
                "has_dp4": true,
                "subgroup_size": 32
            }]
        }"#)
        .unwrap();

        let report = run_local_probe_with_options(
            &[],
            &[],
            Duration::from_millis(100),
            &ProbeOptions {
                disable_plugins: true,
                extra_raw_probes: vec![raw_metal],
                ..Default::default()
            },
        )
        .unwrap();

        let injected = report
            .gpus
            .iter()
            .find(|g| g.adapter_id == "metal:99")
            .expect("extra_raw_probes device must be merged into report.gpus");
        assert_eq!(injected.backend, "metal");
        assert_eq!(injected.vendor, GpuVendor::Apple);
        assert_eq!(injected.gen_id, GpuGenId::AppleMetal);
        assert!(injected.is_unified_memory);
        assert_eq!(injected.vram_total_bytes, 6_356_551_598);
        assert_eq!(injected.vram_free_bytes, 5_368_709_120);
        assert_eq!(injected.est_bw_bps, 100_000_000_000);
    }

    #[test]
    fn ios_metal_gpu_report_clamps_jetsam_and_upgrades_in_place_on_merge_raw_probes() {
        assert!(build_ios_metal_gpu_report(0, 0, "").is_none());

        // 8 GiB iPad (<= 10 GiB -> 74% cap)
        let cap_8 = clamp_ios_available_memory(8 * GIB, 8 * GIB);
        let ios_gpu = build_ios_metal_gpu_report(8 * GIB, 5 * GIB, "iPad15,3").unwrap();
        assert_eq!(ios_gpu.id, "metal");
        assert_eq!(ios_gpu.uuid, "metal:0");
        assert_eq!(ios_gpu.adapter_id, "metal:0");
        assert_eq!(ios_gpu.backend, "metal");
        assert_eq!(ios_gpu.device_index, 0);
        assert_eq!(ios_gpu.vendor, GpuVendor::Apple);
        assert_eq!(ios_gpu.gen_id, GpuGenId::AppleMetal);
        assert!(ios_gpu.is_unified_memory);
        assert!(ios_gpu.has_dp4);
        assert_eq!(ios_gpu.subgroup_size, 32);
        assert_eq!(ios_gpu.name, "iPad15,3");
        assert_eq!(ios_gpu.vram_total_bytes, cap_8);
        assert_eq!(ios_gpu.vram_free_bytes, 5 * GIB);
        assert!(ios_gpu.est_bw_bps > 0);

        // 16 GiB iPad Pro (> 10 GiB -> 88% cap), blank brand fallback, free clamped to cap
        let cap_16 = clamp_ios_available_memory(16 * GIB, 16 * GIB);
        let ios_pro = build_ios_metal_gpu_report(16 * GIB, 15 * GIB, "   ").unwrap();
        assert_eq!(ios_pro.name, "Apple Mobile Metal GPU");
        assert_eq!(ios_pro.vram_total_bytes, cap_16);
        assert_eq!(ios_pro.vram_free_bytes, cap_16);

        // In-place Tier 3 merge_raw_probes upgrade keeps gpus.len() == 1 with metal:0
        let mut rep = LocalProbeReport {
            os: "ios".into(),
            arch: "aarch64".into(),
            cpu_threads: 8,
            os_page_bytes: 16384,
            cpu: None,
            ram_total_bytes: 8 * GIB,
            ram_free_bytes: 5 * GIB,
            disks: vec![],
            gpus: vec![ios_gpu],
            peers: vec![],
        };
        let raw_engine = parse_raw_engine_probe(br#"{
            "schema_version": 1,
            "os": "ios",
            "os_page_bytes": 16384,
            "devices": [{
                "adapter_id": "metal:0",
                "backend": "metal",
                "device_index": 0,
                "vendor": "apple",
                "gen_id": "apple_metal",
                "name": "Apple M3 GPU",
                "is_unified_memory": true,
                "total_bytes": 6356551598,
                "free_bytes": 4831838208,
                "est_bw_bps": 100000000000,
                "has_dp4": true,
                "subgroup_size": 32
            }]
        }"#)
        .unwrap();
        merge_raw_probes(&mut rep, &[raw_engine]);
        assert_eq!(rep.gpus.len(), 1);
        assert_eq!(rep.gpus[0].id, "metal");
        assert_eq!(rep.gpus[0].adapter_id, "metal:0");
        assert_eq!(rep.gpus[0].name, "Apple M3 GPU");
        assert_eq!(rep.gpus[0].vram_free_bytes, 4_831_838_208);
        assert_eq!(rep.gpus[0].est_bw_bps, 100_000_000_000);
    }

    #[test]
    fn ios_ipad_air_m3_probe_preserves_metal_working_set_above_jetsam_ram_free() {
        // Exact 8 GB iPad Air (M3) empirical geometry:
        // RAM total = 8,192 MiB, Jetsam proc_avail = 4,980 MiB, Metal working set = 5,461 MiB.
        let ram_total = 8192 * MIB;
        let proc_avail = 4980 * MIB;
        let clamped_ram_free = clamp_ios_available_memory(ram_total, proc_avail);
        assert_eq!(clamped_ram_free, proc_avail);
        assert!(!ios_entitlement_suspected_missing(ram_total, proc_avail));

        let fallback_gpu = build_ios_metal_gpu_report(ram_total, clamped_ram_free, "iPad15,3").unwrap();
        let mut rep = LocalProbeReport {
            os: "ios".into(),
            arch: "aarch64".into(),
            cpu_threads: 8,
            os_page_bytes: 16384,
            cpu: None,
            ram_total_bytes: ram_total,
            ram_free_bytes: clamped_ram_free,
            disks: vec![],
            gpus: vec![fallback_gpu],
            peers: vec![],
        };

        let metal_ws = 5461 * MIB;
        let raw_metal = parse_raw_engine_probe(
            format!(
                r#"{{
                    "schema_version": 1,
                    "os": "ios",
                    "os_page_bytes": 16384,
                    "devices": [{{
                        "adapter_id": "metal:0",
                        "backend": "metal",
                        "device_index": 0,
                        "vendor": "apple",
                        "gen_id": "apple_metal",
                        "name": "Apple M3 GPU",
                        "is_unified_memory": true,
                        "total_bytes": {metal_ws},
                        "free_bytes": {metal_ws},
                        "est_bw_bps": 100000000000,
                        "has_dp4": true,
                        "subgroup_size": 32
                    }}]
                }}"#
            )
            .as_bytes(),
        )
        .unwrap();
        merge_raw_probes(&mut rep, &[raw_metal]);

        assert_eq!(rep.gpus.len(), 1);
        assert_eq!(rep.gpus[0].id, "metal");
        assert_eq!(rep.gpus[0].vram_total_bytes, metal_ws);
        assert_eq!(
            rep.gpus[0].vram_free_bytes, metal_ws,
            "Metal working set free bytes must not be clamped down to Jetsam ram_free_bytes"
        );
        assert!(rep.gpus[0].vram_free_bytes > rep.ram_free_bytes);
    }
}
