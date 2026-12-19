//! Cluster configuration initialization, peer address resolution, and pairing helpers.

#[cfg(test)]
use crate::keystore::{AgentHostEntry, AgentState, PairedIslandEntry, decode_enroll_token, is_safe_ident};
use crate::keystore::{HostKeystore, accord_default_cache_dir};
use crate::probe::{GpuVendor, LocalProbeReport, run_local_probe};
use accord_config::ClusterConfig;
#[cfg(test)]
use accord_wire::{
    ErrorRspPayload, PairAcceptPayload, PairInitPayload, WireErrorCode, WireOp, generate_nonce_32,
    hex_encode_32, recv_unauth_pair_frame, send_unauth_pair_frame, zeroize_bytes,
};
use anyhow::{Context, Result, bail, ensure};
#[cfg(test)]
use std::collections::BTreeSet;
use std::fs;
#[cfg(test)]
use std::io::{self, BufRead};
#[cfg(test)]
use std::net::TcpListener;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, ToSocketAddrs, UdpSocket};
use std::path::{Path, PathBuf};
use std::time::Duration;
#[cfg(test)]
use std::time::Instant;

pub const DEFAULT_AGENT_PORT: u16 = 30550;
pub const DEFAULT_JOIN_PORT: u16 = 30551;

pub struct InitArgs {
    pub config: PathBuf,
    pub force: bool,
}

#[cfg(test)]
pub struct EnrollArgs {
    pub token_env: Option<String>,
    pub cache_dir: Option<PathBuf>,
}

/// Parse `<host:port>` or `<host>` (applying `default_port` when port is omitted).
pub fn parse_peer_socket_addr(raw: &str, default_port: u16) -> Result<SocketAddr> {
    let trimmed = raw.trim();
    ensure!(!trimmed.is_empty(), "peer address must not be empty");
    if let Ok(sa) = trimmed.parse::<SocketAddr>() {
        return Ok(sa);
    }
    let with_port = if trimmed.starts_with('[') && trimmed.ends_with(']') {
        format!("{trimmed}:{default_port}")
    } else if !trimmed.contains(':') {
        format!("{trimmed}:{default_port}")
    } else {
        trimmed.to_string()
    };
    if let Ok(sa) = with_port.parse::<SocketAddr>() {
        return Ok(sa);
    }
    let mut resolved = with_port
        .to_socket_addrs()
        .with_context(|| format!("failed to resolve peer address {trimmed:?}"))?;
    resolved
        .next()
        .with_context(|| format!("no socket address resolved for {trimmed:?}"))
}

/// Determine a friendly local interface IP hint without sending any network traffic.
pub fn detect_local_ip_hint() -> IpAddr {
    if let Ok(sock) = UdpSocket::bind("0.0.0.0:0")
        && sock.connect("192.0.2.1:80").is_ok()
        && let Ok(local) = sock.local_addr()
        && !local.ip().is_unspecified()
    {
        return local.ip();
    }
    IpAddr::V4(Ipv4Addr::LOCALHOST)
}

pub fn format_toml_path(path: &Path) -> String {
    path.to_string_lossy()
        .replace('\\', "/")
        .replace('"', "\\\"")
}

/// Render `[islands.<island_id>]` + `[islands.<island_id>.units]` from real `accord-probe` hardware.
///
/// NEVER synthesizes a fake `igpu` UMA when `probe.gpus` is empty: if 0 usable GPUs exist on a host,
/// marks compute unavailable (`use = false`) rather than inventing a fictitious UMA device.
pub fn render_island_toml_block(
    island_id: &str,
    address: SocketAddr,
    hw: Option<&LocalProbeReport>,
    cache_dir: Option<&Path>,
) -> String {
    let mut out = format!("[islands.{island_id}]\naddress = \"{address}\"\n[islands.{island_id}.units]\n");
    match hw {
        Some(probe) if !probe.gpus.is_empty() => {
            let discrete_count = probe.gpus.iter().filter(|g| !g.is_unified_memory).count();
            if discrete_count > 0 {
                let vram_margin = if probe.os.eq_ignore_ascii_case("windows") {
                    "-1728MiB"
                } else {
                    "-1536MiB"
                };
                for idx in 0..discrete_count {
                    out.push_str(&format!(
                        "gpu{}_vram = {{ use = true, budget = \"{vram_margin}\" }}\n",
                        idx + 1
                    ));
                }
                out.push_str("sys_ram = { use = true, budget = \"free:65%\", by = \"gpu1\" }\n");
                let by_unit = if discrete_count == 1 { "gpu1" } else { "auto" };
                if let Some(cd) = cache_dir.filter(|p| !p.as_os_str().is_empty()) {
                    out.push_str(&format!(
                        "cache_0 = {{ use = true, cache_dir = \"{}\", max = \"96GiB\", spill = \"0\", by = \"{by_unit}\" }}\n",
                        format_toml_path(cd)
                    ));
                }
            } else if (probe.os.eq_ignore_ascii_case("ios")
                || probe.os.eq_ignore_ascii_case("ipados"))
                && probe.gpus[0].vendor == GpuVendor::Apple
            {
                // iOS/iPadOS Metal: read-only file-backed mmap weights stay off Jetsam
                // phys_footprint and are bounded by Metal working set minus 640 MiB headroom.
                out.push_str("metal_vram = { use = true, budget = \"-640MiB\" }\n");
                if let Some(cd) = cache_dir.filter(|p| !p.as_os_str().is_empty()) {
                    out.push_str(&format!(
                        "cache_0 = {{ use = true, cache_dir = \"{}\", max = \"80GiB\", spill = \"0\", by = \"metal\" }}\n",
                        format_toml_path(cd)
                    ));
                }
            } else {
                // Real detected unified-memory GPU (APU iGPU / macOS Apple Silicon / Android UMA).
                let uma_unit = if probe.gpus[0].vendor == GpuVendor::Apple {
                    "metal"
                } else {
                    "igpu"
                };
                out.push_str(&format!(
                    "sys_ram = {{ use = true, budget = \"free:65%\", spill = \"0\", by = \"{uma_unit}\" }}\n"
                ));
                if let Some(cd) = cache_dir.filter(|p| !p.as_os_str().is_empty()) {
                    out.push_str(&format!(
                        "cache_0 = {{ use = true, cache_dir = \"{}\", max = \"80GiB\", spill = \"0\", by = \"{uma_unit}\" }}\n",
                        format_toml_path(cd)
                    ));
                }
            }
        }
        Some(_) => {
            // 0 usable GPUs detected by accord-probe: mark compute unavailable rather than
            // fabricating a fictitious `igpu` UMA stage.
            out.push_str("# Compute unavailable: 0 usable GPUs detected by accord-probe\n");
            out.push_str("sys_ram = { use = false, budget = \"0B\", by = \"none\" }\n");
        }
        None => {
            let default_margin = if cfg!(windows) { "-1728MiB" } else { "-1536MiB" };
            out.push_str(&format!(
                "gpu1_vram = {{ use = true, budget = \"{default_margin}\" }}\n"
            ));
            out.push_str("sys_ram = { use = true, budget = \"free:65%\", by = \"gpu1\" }\n");
        }
    }
    out
}

/// Synthesize a complete `[cluster]` + `[islands.<host_id>]` TOML configuration for this Host.
/// Fails closed if 0 usable GPUs/APUs were detected (refusing to invent a fictitious `igpu` UMA).
pub fn synthesize_host_config_toml(
    host_id: &str,
    host_addr: SocketAddr,
    hw: &LocalProbeReport,
    cache_dir: &Path,
) -> Result<String> {
    ensure!(
        !hw.gpus.is_empty(),
        "no usable GPU/APU detected on host '{host_id}' by accord-probe (compute unavailable; refusing to synthesize fictitious igpu UMA)"
    );
    let leader_unit = if hw.gpus.iter().any(|g| !g.is_unified_memory) {
        "gpu1"
    } else if hw.gpus[0].vendor == GpuVendor::Apple {
        "metal"
    } else {
        "igpu"
    };
    let mut doc = format!(
        "# Auto-generated by Accord\n[cluster]\nhost = \"{host_id}\"\nleader = \"{host_id}.{leader_unit}\"\nwire_quant = \"q8_0\"\n\n"
    );
    doc.push_str(&render_island_toml_block(
        host_id,
        host_addr,
        Some(hw),
        Some(cache_dir),
    ));
    Ok(doc)
}

#[cfg(test)]
fn strip_island_sections(toml_src: &str, island_id: &str) -> String {
    let hdr_main = format!("[islands.{island_id}]");
    let hdr_units = format!("[islands.{island_id}.units]");
    let mut out = String::with_capacity(toml_src.len());
    let mut skipping = false;
    for line in toml_src.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            skipping = trimmed == hdr_main || trimmed == hdr_units;
        }
        if !skipping {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

#[cfg(test)]
fn upsert_island_in_config(config_path: &Path, island_id: &str, island_block: &str) -> Result<()> {
    let existing = fs::read_to_string(config_path)
        .with_context(|| format!("failed to read {}", config_path.display()))?;
    let mut cleaned = strip_island_sections(&existing, island_id);
    if !cleaned.ends_with('\n') {
        cleaned.push('\n');
    }
    cleaned.push('\n');
    cleaned.push_str(island_block);
    let _ = ClusterConfig::parse_accord_toml(&cleaned)
        .and_then(|c| c.validate())
        .context("generated cluster configuration failed validation")?;
    fs::write(config_path, cleaned)
        .with_context(|| format!("failed to update {}", config_path.display()))?;
    Ok(())
}

#[cfg(test)]
fn next_available_worker_id(taken: &BTreeSet<String>) -> String {
    for i in 1..=9999 {
        let cand = format!("worker_{i}");
        if !taken.contains(&cand) {
            return cand;
        }
    }
    "worker_extra".to_string()
}

pub fn run_init(args: InitArgs) -> Result<()> {
    if args.config.exists() && !args.force {
        bail!(
            "{} already exists (pass `--force` to overwrite or use `accord link open` to pair workers)",
            args.config.display()
        );
    }
    let host_id = "host_main";
    let cache_dir = accord_default_cache_dir()?;
    let hw = run_local_probe(std::slice::from_ref(&cache_dir), &[], Duration::from_secs(1))?;
    let host_island_addr = SocketAddr::new(detect_local_ip_hint(), DEFAULT_AGENT_PORT);
    let doc = synthesize_host_config_toml(host_id, host_island_addr, &hw, &cache_dir)?;
    let norm = ClusterConfig::parse_accord_toml(&doc)?.validate()?;

    if let Some(parent) = args.config.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args.config, &doc)
        .with_context(|| format!("failed to write {}", args.config.display()))?;

    let mut ks = HostKeystore::load_or_init(&norm.host_island)?;
    ks.host_id = norm.host_island.clone();
    ks.save()?;

    println!(
        "Initialized {} (host='{}', leader='{}')",
        args.config.display(),
        norm.host_island,
        norm.leader_id()
    );
    Ok(())
}

#[cfg(test)]
pub(crate) fn accept_incoming_joins(
    listener: &TcpListener,
    join_token: &str,
    join_count: usize,
    config_path: &Path,
    ks: &mut HostKeystore,
    ttl: Duration,
) -> Result<()> {
    let deadline = Instant::now() + ttl;
    let mut accepted = 0usize;
    let mut bad_attempts = 0usize;

    while accepted < join_count {
        if Instant::now() >= deadline {
            bail!("timed out waiting for worker join connection(s)");
        }
        let (mut sock, peer_addr) = match listener.accept() {
            Ok(pair) => pair,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(20));
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        let _ = sock.set_nonblocking(false);
        let _ = sock.set_read_timeout(Some(Duration::from_secs(10)));
        let _ = sock.set_write_timeout(Some(Duration::from_secs(10)));

        let (op, payload) = match recv_unauth_pair_frame(&mut sock, true) {
            Ok(Some(pair)) => pair,
            Ok(None) => continue,
            Err(err) => {
                eprintln!("ignoring malformed join frame from {peer_addr}: {err:#}");
                continue;
            }
        };
        if op != WireOp::PairInit {
            continue;
        }
        let init = match PairInitPayload::decode(&payload) {
            Ok(init) => init,
            Err(err) => {
                eprintln!("ignoring invalid PairInit payload from {peer_addr}: {err:#}");
                continue;
            }
        };
        if !init.verify_code(join_token) {
            bad_attempts += 1;
            let err = ErrorRspPayload {
                code: WireErrorCode::ProtocolViolation,
                plan_epoch: 0,
                req_id: 0,
                op_seq: 0,
                slot_id: 0,
                message: "invalid join code".to_string(),
            };
            let _ = send_unauth_pair_frame(&mut sock, false, WireOp::ErrorRsp, &err.encode()?);
            ensure!(
                bad_attempts < 5,
                "aborting --listen-join after 5 invalid join attempts"
            );
            continue;
        }

        let norm_now = ClusterConfig::load_path(config_path)?.validate()?;
        let mut taken: BTreeSet<String> = norm_now.islands.keys().cloned().collect();
        taken.extend(ks.all_islands().keys().cloned());

        let island_id = match init.desired_island_id.as_deref() {
            Some(req_id) if is_safe_ident(req_id) && req_id != ks.host_id => req_id.to_string(),
            _ => next_available_worker_id(&taken),
        };
        let worker_port = init.agent_listen_port.unwrap_or(DEFAULT_AGENT_PORT);
        let worker_addr = SocketAddr::new(peer_addr.ip(), worker_port);

        let parsed_hw: Option<LocalProbeReport> = init
            .agent_hardware_json
            .as_deref()
            .and_then(|j| serde_json::from_str(j).ok());
        let worker_cache_dir = parsed_hw
            .as_ref()
            .and_then(|h| h.disks.first().map(|d| d.path.clone()))
            .unwrap_or_else(|| "/var/cache/accord".to_string());

        let island_secret = generate_nonce_32()?;
        let server_nonce = generate_nonce_32()?;
        let accept = PairAcceptPayload::build(
            join_token,
            &init.client_nonce,
            server_nonce,
            &ks.host_id,
            &island_id,
            &worker_cache_dir,
            init.agent_hardware_json.as_deref().unwrap_or("{}"),
            &island_secret,
        );
        send_unauth_pair_frame(&mut sock, false, WireOp::PairAccept, &accept.encode()?)?;

        ks.upsert_island(PairedIslandEntry {
            island_id: island_id.clone(),
            address: worker_addr,
            secret_hex: hex_encode_32(&island_secret),
            cache_dir: worker_cache_dir.clone(),
            slot_num: None,
            hostname: None,
        });
        ks.save()?;

        let block = render_island_toml_block(
            &island_id,
            worker_addr,
            parsed_hw.as_ref(),
            Some(Path::new(&worker_cache_dir)),
        );
        upsert_island_in_config(config_path, &island_id, &block)?;
        accepted += 1;
        println!(
            "Joined island '{island_id}' ({worker_addr}) [{accepted}/{join_count}] -> {}",
            config_path.display()
        );
    }
    Ok(())
}

#[cfg(test)]
pub fn run_enroll(args: EnrollArgs) -> Result<()> {
    let mut raw_tok = if let Some(var_name) = &args.token_env {
        std::env::var(var_name)
            .with_context(|| format!("enrollment token env var {var_name:?} is not set"))?
    } else if let Ok(v) = std::env::var("ACCORD_ENROLL_TOKEN") {
        v
    } else {
        let mut line = String::new();
        let n = io::stdin()
            .lock()
            .read_line(&mut line)
            .context("failed to read enrollment token from stdin")?;
        ensure!(n > 0, "stdin reached EOF before reading enrollment token");
        line
    };

    let decoded = decode_enroll_token(&raw_tok);
    unsafe {
        zeroize_bytes(raw_tok.as_bytes_mut());
    }
    let (island_id, host_id, mut secret) = decoded?;

    let cache_dir = match args.cache_dir {
        Some(dir) => {
            fs::create_dir_all(&dir)
                .with_context(|| format!("failed to create cache_dir {}", dir.display()))?;
            dir
        }
        None => accord_default_cache_dir()?,
    };

    let state = AgentState::from_host_entry(AgentHostEntry {
        host_id: host_id.clone(),
        island_id: island_id.clone(),
        secret_hex: hex_encode_32(&secret),
        cache_dir: cache_dir.to_string_lossy().into_owned(),
    });
    zeroize_bytes(&mut secret);
    state.save()?;
    println!(
        "Enrolled island '{island_id}' for host '{host_id}' (cache: {})",
        cache_dir.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe::{GpuDeviceReport, GpuGenId};

    fn empty_gpu_probe() -> LocalProbeReport {
        LocalProbeReport {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_threads: 8,
            os_page_bytes: 4096,
            cpu: None,
            ram_total_bytes: 32 * 1024 * 1024 * 1024,
            ram_free_bytes: 24 * 1024 * 1024 * 1024,
            disks: vec![],
            gpus: vec![],
            peers: vec![],
        }
    }

    #[test]
    fn never_synthesizes_fake_igpu_uma_when_zero_gpus_probed() {
        let addr: SocketAddr = "192.0.2.50:30550".parse().unwrap();
        let hw0 = empty_gpu_probe();

        let block = render_island_toml_block("headless_node", addr, Some(&hw0), None);
        assert!(!block.contains("igpu"), "must NEVER fabricate fake igpu: {block}");
        assert!(block.contains("use = false"), "must mark compute unavailable: {block}");

        // Host config synthesis must fail closed when 0 usable GPUs exist.
        assert!(synthesize_host_config_toml("host_main", addr, &hw0, Path::new("/tmp/c")).is_err());

        // Real detected AMD APU UMA DOES emit real igpu config!
        let mut hw_apu = empty_gpu_probe();
        hw_apu.gpus.push(GpuDeviceReport {
            id: "igpu".into(),
            name: "AMD Radeon Graphics".into(),
            vram_total_bytes: 16 * 1024 * 1024 * 1024,
            vram_free_bytes: 12 * 1024 * 1024 * 1024,
            adapter_id: "vulkan:0".into(),
            backend: "vulkan".into(),
            device_index: 0,
            vendor: GpuVendor::Amd,
            gen_id: GpuGenId::AmdVegaGcn,
            is_unified_memory: true,
            est_bw_bps: 45_000_000_000,
            ..Default::default()
        });
        let apu_doc = synthesize_host_config_toml("host_apu", addr, &hw_apu, Path::new("/tmp/c")).unwrap();
        assert!(apu_doc.contains("leader = \"host_apu.igpu\""));
        assert!(ClusterConfig::parse_accord_toml(&apu_doc).unwrap().validate().is_ok());
    }

    #[test]
    fn render_island_toml_block_uses_metal_vram_640mib_headroom_on_ios_only() {
        let addr: SocketAddr = "192.0.2.55:30550".parse().unwrap();
        let make_apple_probe = |os: &str| LocalProbeReport {
            os: os.into(),
            arch: "aarch64".into(),
            cpu_threads: 8,
            os_page_bytes: 16384,
            cpu: None,
            ram_total_bytes: 8 * 1024 * 1024 * 1024,
            ram_free_bytes: 4980 * 1024 * 1024,
            disks: vec![],
            gpus: vec![GpuDeviceReport {
                id: "metal".into(),
                name: "Apple M3 GPU".into(),
                vram_total_bytes: 5461 * 1024 * 1024,
                vram_free_bytes: 5461 * 1024 * 1024,
                adapter_id: "metal:0".into(),
                backend: "metal".into(),
                device_index: 0,
                vendor: GpuVendor::Apple,
                gen_id: GpuGenId::AppleMetal,
                is_unified_memory: true,
                est_bw_bps: 100_000_000_000,
                ..Default::default()
            }],
            peers: vec![],
        };

        let ios_block = render_island_toml_block("ipad_m3", addr, Some(&make_apple_probe("ios")), None);
        assert!(
            ios_block.contains("metal_vram = { use = true, budget = \"-640MiB\" }"),
            "iOS island must default to metal_vram with 640 MiB headroom: {ios_block}"
        );
        assert!(!ios_block.contains("free:65%"), "iOS must not clamp Metal to 65% of RAM: {ios_block}");

        let ipados_block =
            render_island_toml_block("ipad_m3", addr, Some(&make_apple_probe("iPadOS")), None);
        assert!(
            ipados_block.contains("metal_vram = { use = true, budget = \"-640MiB\" }"),
            "iPadOS island must match iOS metal_vram headroom default: {ipados_block}"
        );

        // macOS Apple Silicon stays unchanged (sys_ram free:65% by metal).
        let mac_block = render_island_toml_block("mac_mini", addr, Some(&make_apple_probe("macos")), None);
        assert!(
            mac_block.contains("sys_ram = { use = true, budget = \"free:65%\", spill = \"0\", by = \"metal\" }"),
            "macOS island must stay unchanged: {mac_block}"
        );

        // Windows discrete GPU defaults to WDDM-safe -1728MiB while Linux stays -1536MiB.
        let make_discrete = |os: &str| {
            let mut p = empty_gpu_probe();
            p.os = os.into();
            p.gpus.push(GpuDeviceReport {
                id: "gpu1".into(),
                name: "RTX 4070 Ti SUPER".into(),
                vram_total_bytes: 16 * 1024 * 1024 * 1024,
                vram_free_bytes: 14 * 1024 * 1024 * 1024,
                adapter_id: "cuda:0".into(),
                backend: "cuda".into(),
                device_index: 0,
                vendor: GpuVendor::Nvidia,
                gen_id: GpuGenId::NvidiaAda,
                is_unified_memory: false,
                est_bw_bps: 672_000_000_000,
                ..Default::default()
            });
            p
        };
        let win_block = render_island_toml_block("win_pc", addr, Some(&make_discrete("windows")), None);
        assert!(win_block.contains("gpu1_vram = { use = true, budget = \"-1728MiB\" }"));
        let lin_block = render_island_toml_block("lin_pc", addr, Some(&make_discrete("linux")), None);
        assert!(lin_block.contains("gpu1_vram = { use = true, budget = \"-1536MiB\" }"));
    }
}
