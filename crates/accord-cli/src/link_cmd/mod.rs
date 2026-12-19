//! `accord link` — 1:1 Host<->Island pairing and standby daemon lifecycle:
//! - bare `accord link`: auto-start standby daemon if already paired, else interactive menu
//! - `accord link open [-y]`: display session-fixed 8-char Pair Code (`XXXX-XXXX`, 31-char alphabet) after
//!   mandatory security notice consent gate, with in-place re-link & atomic TOML replacement
//! - `accord link into <ip> [code]` (alias `join`): retry-connect, store credential under
//!   `host_id`, cleanly hand off any local agent bound to the same port, then stay in standby.

mod into;
mod open;

pub use into::{join_host_from_worker_inprocess, run_link_into};
#[allow(unused_imports)]
pub(crate) use into::{join_host_from_worker_with_retry, stop_existing_agent_on_same_port_in};
pub use open::run_link_open;
#[allow(unused_imports)]
pub(crate) use open::{MAX_SEEN_NONCES, accept_link_loop, accept_link_loop_with_confirm};

use crate::agent_daemon::{ManagedAgentArgs, run_managed_agent_with_ports};
use crate::keystore::AgentState;
use crate::tui::{is_interactive_tty, prompt_choice, prompt_confirm, prompt_line};
use accord_wire::generate_nonce_32;
use anyhow::{Result, bail};
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::time::Duration;

const PAIR_CODE_ALPHABET: &[u8] = b"23456789ABCDEFGHJKMNPQRSTUVWXYZ";
pub const MAX_LINK_FAILED_ATTEMPTS: usize = 5;
pub const LINK_FAIL_BACKOFF: Duration = Duration::from_millis(500);
pub const DEFAULT_LINK_TIMEOUT_SECS: u64 = 300;

/// Generate a fresh 8-character human-friendly Pair Code (`XXXX-XXXX`, 31-char alphabet excluding
/// visually ambiguous `0/O/1/I/L`; case-insensitive and hyphen-optional on input).
pub fn generate_pair_code() -> Result<String> {
    let raw = generate_nonce_32()?;
    let mut out = String::with_capacity(9);
    let n = PAIR_CODE_ALPHABET.len() as u32;
    for i in 0..8usize {
        if i == 4 {
            out.push('-');
        }
        let chunk = u32::from_le_bytes([
            raw[i * 4],
            raw[i * 4 + 1],
            raw[i * 4 + 2],
            raw[i * 4 + 3],
        ]);
        out.push(PAIR_CODE_ALPHABET[(chunk % n) as usize] as char);
    }
    Ok(out)
}

pub struct LinkOpenArgs {
    pub auto_accept: bool,
    pub bind: Option<SocketAddr>,
    pub config_override: Option<PathBuf>,
    pub max_accept: Option<usize>,
    pub timeout_secs: u64,
}

pub struct LinkIntoArgs {
    pub target: String,
    pub code: Option<String>,
    pub island: Option<String>,
    pub bind: SocketAddr,
    pub stage_port: Option<u16>,
    pub expert_port: Option<u16>,
    pub cache_dir: Option<PathBuf>,
    pub engine_bin: Option<PathBuf>,
    pub retry_secs: u64,
}

pub struct LinkStandbyArgs {
    pub bind: SocketAddr,
    pub stage_port: Option<u16>,
    pub expert_port: Option<u16>,
    pub cache_dir: Option<PathBuf>,
    pub engine_bin: Option<PathBuf>,
}

/// Format the copy-paste worker pairing command (`accord link into <ip>:<port> <code>`).
pub(crate) fn format_worker_join_cmd(display_ip: IpAddr, port: u16, code: &str) -> String {
    format!("accord link into {display_ip}:{port} {code}")
}

/// Entrypoint for bare `accord link`: start standby daemon if already paired, else numbered menu.
pub fn run_link_default(args: LinkStandbyArgs, non_interactive: bool) -> Result<()> {
    if let Some(saved) = AgentState::load()? {
        let active = saved.active_hosts();
        if active.len() <= 1 {
            println!(
                "Starting Accord Link standby (island '{}' -> host '{}')...",
                saved.island_id, saved.host_id
            );
        } else {
            let names: Vec<String> = active
                .iter()
                .map(|e| format!("{} (island '{}')", e.host_id, e.island_id))
                .collect();
            println!(
                "Starting Accord Link standby for {} hosts: {}...",
                active.len(),
                names.join(", ")
            );
        }
        return run_managed_agent_with_ports(
            ManagedAgentArgs {
                island: None,
                bind: args.bind,
                engine_bin: args.engine_bin,
                cache_dir: args.cache_dir,
                secret_file: None,
                secret_env: None,
                secret_stdin: false,
                join: None,
                join_code: None,
                join_code_stdin: false,
            },
            args.stage_port,
            args.expert_port,
        );
    }

    if non_interactive || !is_interactive_tty() {
        bail!(
            "this machine is not linked yet; run `accord link open` on Host \
             or `accord link into <ip> [paircode]` on a worker"
        );
    }

    let choice = prompt_choice(
        "Accord Link — select mode:",
        &[
            ("open", "Open pairing receiver (Host)"),
            ("into <ip>", "Connect into an open Host and stay in standby (Worker)"),
        ],
        0,
    )?;

    match choice {
        0 => {
            let auto_accept = prompt_confirm(
                "Auto-accept requests with matching Pair Code (-y)?",
                false,
            )?;
            run_link_open(LinkOpenArgs {
                auto_accept,
                bind: None,
                config_override: None,
                max_accept: None,
                timeout_secs: DEFAULT_LINK_TIMEOUT_SECS,
            })
        }
        _ => {
            let target = prompt_line("Host IP or host:port", None)?;
            let code = prompt_line(
                "8-char Pair Code shown on Host (e.g. XXXX-XXXX; hyphens/spaces/case optional)",
                None,
            )?;
            run_link_into(LinkIntoArgs {
                target,
                code: Some(code),
                island: None,
                bind: args.bind,
                stage_port: args.stage_port,
                expert_port: args.expert_port,
                cache_dir: args.cache_dir,
                engine_bin: args.engine_bin,
                retry_secs: 180,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::open::{
        MAX_SEEN_NONCES, accept_link_loop_with_confirm, confirm_pairing_security_gate,
    };
    use crate::keystore::{HostKeystore, PairedIslandEntry};
    use accord_config::ClusterConfig;
    use accord_wire::{
        PairAcceptPayload, PairInitPayload, WireOp, recv_unauth_pair_frame,
        send_unauth_pair_frame,
    };
    use std::fs;
    use std::io;
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::net::TcpStream;

    #[test]
    fn pair_code_stays_valid_for_session_enforces_replay_and_lockout_with_fresh_secrets() {
        // 1. Generated Pair Code format: XXXX-XXXX, zero 0/O/1/I/L.
        for _ in 0..16 {
            let code = generate_pair_code().unwrap();
            assert_eq!(code.len(), 9, "expected XXXX-XXXX, got {code}");
            assert_eq!(&code[4..5], "-");
            for ch in code.chars().filter(|&c| c != '-') {
                assert!(
                    !matches!(ch, '0' | 'O' | '1' | 'I' | 'L'),
                    "ambiguous char {ch:?} in {code}"
                );
                assert!(PAIR_CODE_ALPHABET.contains(&(ch as u8)));
            }
        }

        let _guard = crate::ux_e2e_tests::ACCORD_HOME_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let root = std::env::temp_dir().join(format!(
            "accord_link_open_session_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let cfg_path = root.join("cluster.toml");
        fs::write(
            &cfg_path,
            "[cluster]\nhost = \"host_main\"\nleader = \"host_main.gpu1\"\n\
             [islands.host_main]\naddress = \"127.0.0.1:30550\"\n\
             [islands.host_main.units]\ngpu1_vram = { use = true, budget = \"8GiB\" }\n",
        )
        .unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let session_code = generate_pair_code().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let cfg_bg = cfg_path.clone();
        let code_bg = session_code.clone();

        let prev_home = std::env::var_os("ACCORD_HOME");
        // SAFETY: serialized by ACCORD_HOME_LOCK.
        unsafe { std::env::set_var("ACCORD_HOME", &root) };

        let srv = std::thread::spawn(move || {
            let mut ks = HostKeystore::new("host_main");
            accept_link_loop(
                &listener,
                &code_bg,
                "host_main",
                true,
                Some(2),
                Some(Duration::from_secs(30)),
                Duration::ZERO,
                &cfg_bg,
                &mut ks,
                &stop_bg,
            )
            .unwrap();
            ks
        });

        // 2. Wrong Pair Code is rejected without killing listener (< 5 failures).
        {
            let mut sock = TcpStream::connect(addr).unwrap();
            let nonce = generate_nonce_32().unwrap();
            let bad = PairInitPayload::build(
                "AAAA-BBBB",
                "host_main",
                None,
                Some(30550),
                Some(r#"{"hostname":"bad-box"}"#.into()),
                nonce,
            );
            send_unauth_pair_frame(&mut sock, true, WireOp::PairInit, &bad.encode().unwrap())
                .unwrap();
            let (op, _) = recv_unauth_pair_frame(&mut sock, false).unwrap().unwrap();
            assert_eq!(op, WireOp::ErrorRsp);
        }

        // 3. First valid peer pairs with lowercase hyphen-omitted session code.
        let nonce1 = generate_nonce_32().unwrap();
        let init1 = PairInitPayload::build(
            &session_code.replace('-', "").to_ascii_lowercase(),
            "host_main",
            None,
            Some(30551),
            Some(r#"{"hostname":"mini-pc-1"}"#.into()),
            nonce1,
        );
        let init1_bytes = init1.encode().unwrap();
        let sec1 = {
            let mut sock = TcpStream::connect(addr).unwrap();
            send_unauth_pair_frame(&mut sock, true, WireOp::PairInit, &init1_bytes).unwrap();
            let (op, rsp) = recv_unauth_pair_frame(&mut sock, false).unwrap().unwrap();
            assert_eq!(op, WireOp::PairAccept);
            let acc = PairAcceptPayload::decode(&rsp).unwrap();
            acc.verify_and_unmask(&session_code, &nonce1).unwrap()
        };

        // 4. Replaying the exact captured PairInit (same client_nonce) MUST be rejected!
        {
            let mut sock = TcpStream::connect(addr).unwrap();
            send_unauth_pair_frame(&mut sock, true, WireOp::PairInit, &init1_bytes).unwrap();
            let (op, _) = recv_unauth_pair_frame(&mut sock, false).unwrap().unwrap();
            assert_eq!(op, WireOp::ErrorRsp, "replayed client_nonce must be rejected");
        }

        // 5. Second peer succeeds using the SAME session_code with a fresh nonce & receives a fresh secret!
        let nonce2 = generate_nonce_32().unwrap();
        let sec2 = {
            let mut sock = TcpStream::connect(addr).unwrap();
            let init2 = PairInitPayload::build(
                &session_code,
                "host_main",
                None,
                Some(30552),
                Some(r#"{"hostname":"mini-pc-2"}"#.into()),
                nonce2,
            );
            send_unauth_pair_frame(&mut sock, true, WireOp::PairInit, &init2.encode().unwrap())
                .unwrap();
            let (op, rsp) = recv_unauth_pair_frame(&mut sock, false).unwrap().unwrap();
            assert_eq!(op, WireOp::PairAccept);
            let acc = PairAcceptPayload::decode(&rsp).unwrap();
            acc.verify_and_unmask(&session_code, &nonce2).unwrap()
        };
        assert_ne!(sec1, sec2, "each accepted peer must receive a fresh 256-bit secret");

        let ks = srv.join().unwrap();
        assert_eq!(ks.all_islands().len(), 2);
        let slots: Vec<u32> = ks.all_islands().values().filter_map(|e| e.slot_num).collect();
        assert_eq!(slots, vec![1, 2]);
        let hosts: Vec<&str> = ks
            .all_islands()
            .values()
            .filter_map(|e| e.hostname.as_deref())
            .collect();
        assert_eq!(hosts, vec!["mini-pc-1", "mini-pc-2"]);

        // 6. Five failed attempts trigger automatic lockout and close the listener.
        let l_lock = TcpListener::bind("127.0.0.1:0").unwrap();
        l_lock.set_nonblocking(true).unwrap();
        let addr_lock = l_lock.local_addr().unwrap();
        let stop_lock = Arc::new(AtomicBool::new(false));
        let stop_lock_bg = Arc::clone(&stop_lock);
        let cfg_lock = cfg_path.clone();
        let srv_lock = std::thread::spawn(move || {
            let mut ks_lock = HostKeystore::new("host_main");
            accept_link_loop(
                &l_lock,
                "WXYZ-2345",
                "host_main",
                true,
                None,
                Some(Duration::from_secs(30)),
                Duration::ZERO,
                &cfg_lock,
                &mut ks_lock,
                &stop_lock_bg,
            )
        });
        for _ in 0..MAX_LINK_FAILED_ATTEMPTS {
            let mut sock = TcpStream::connect(addr_lock).unwrap();
            let nonce = generate_nonce_32().unwrap();
            let bad = PairInitPayload::build(
                "9999-9999",
                "host_main",
                None,
                Some(30550),
                None,
                nonce,
            );
            send_unauth_pair_frame(&mut sock, true, WireOp::PairInit, &bad.encode().unwrap())
                .unwrap();
            let (op, _) = recv_unauth_pair_frame(&mut sock, false).unwrap().unwrap();
            assert_eq!(op, WireOp::ErrorRsp);
        }
        let lock_err = srv_lock.join().unwrap().unwrap_err().to_string();
        assert!(lock_err.contains("locked out"), "got: {lock_err}");

        if let Some(prev) = prev_home {
            unsafe { std::env::set_var("ACCORD_HOME", prev) };
        } else {
            unsafe { std::env::remove_var("ACCORD_HOME") };
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn in_place_relink_keeps_slot_rotates_secret_replaces_toml_and_protects_host_id() {
        let _guard = crate::ux_e2e_tests::ACCORD_HOME_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let root = std::env::temp_dir().join(format!(
            "accord_link_relink_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let cfg_path = root.join("cluster.toml");
        fs::write(
            &cfg_path,
            "[cluster]\nhost = \"host_main\"\nleader = \"host_main.gpu1\"\n\n\
             [islands.host_main]\naddress = \"127.0.0.1:30550\"\n\
             [islands.host_main.units]\ngpu1_vram = { use = true, budget = \"8GiB\" }\n\n\
             [islands.worker_1]\naddress = \"127.0.0.1:30560\"\n\
             [islands.worker_1.units]\nsys_ram = { use = true, budget = \"8GiB\", by = \"cpu\" }\n\
             [islands.worker_1.tune]\nmax_chunk = \"256\"\n",
        )
        .unwrap();

        let prev_home = std::env::var_os("ACCORD_HOME");
        // SAFETY: serialized by ACCORD_HOME_LOCK.
        unsafe { std::env::set_var("ACCORD_HOME", &root) };

        let old_sec = "aa".repeat(32);
        let mut ks = HostKeystore::new("host_main");
        ks.upsert_island(PairedIslandEntry {
            island_id: "worker_1".into(),
            address: "127.0.0.1:30560".parse().unwrap(),
            secret_hex: old_sec.clone(),
            cache_dir: String::new(),
            slot_num: Some(7),
            hostname: Some("old-mini".into()),
        });
        ks.save().unwrap();

        // 0. Under auto-accept (-y), attempting to overwrite an existing island MUST be rejected
        //    without mutating the keystore or cluster.toml!
        let listener_y = TcpListener::bind("127.0.0.1:0").unwrap();
        listener_y.set_nonblocking(true).unwrap();
        let addr_y = listener_y.local_addr().unwrap();
        let code_y = generate_pair_code().unwrap();
        let code_y_bg = code_y.clone();
        let cfg_y_bg = cfg_path.clone();
        let stop_y = Arc::new(AtomicBool::new(false));
        let stop_y_bg = Arc::clone(&stop_y);
        let srv_y = std::thread::spawn(move || {
            let mut ks_bg = HostKeystore::load_or_init("host_main").unwrap();
            accept_link_loop(
                &listener_y,
                &code_y_bg,
                "host_main",
                true,
                Some(1),
                Some(Duration::from_secs(10)),
                Duration::ZERO,
                &cfg_y_bg,
                &mut ks_bg,
                &stop_y_bg,
            )
            .unwrap();
            ks_bg
        });
        for desired in [Some("worker_1".to_string()), None] {
            let mut sock = TcpStream::connect(addr_y).unwrap();
            let init_relink = PairInitPayload::build(
                &code_y,
                "host_main",
                desired,
                Some(30560),
                Some(r#"{"hostname":"silent-overwrite"}"#.into()),
                generate_nonce_32().unwrap(),
            );
            send_unauth_pair_frame(&mut sock, true, WireOp::PairInit, &init_relink.encode().unwrap())
                .unwrap();
            let (op, rsp) = recv_unauth_pair_frame(&mut sock, false).unwrap().unwrap();
            assert_eq!(op, WireOp::ErrorRsp, "-y must refuse silent overwrite of existing island");
            let err = accord_wire::ErrorRspPayload::decode(&rsp).unwrap();
            assert!(
                err.message.contains("auto-accept (-y)"),
                "expected auto-accept overwrite refusal, got: {}",
                err.message
            );
        }
        stop_y.store(true, Ordering::SeqCst);
        let ks_after_y = srv_y.join().unwrap();
        assert_eq!(
            ks_after_y.all_islands()["worker_1"].secret_hex,
            old_sec,
            "rejected -y relink must not rotate secret"
        );

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let code = generate_pair_code().unwrap();
        let code_bg = code.clone();
        let cfg_bg = cfg_path.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);

        let srv = std::thread::spawn(move || {
            let mut ks_bg = HostKeystore::load_or_init("host_main").unwrap();
            let mut prompts = Vec::new();
            accept_link_loop_with_confirm(
                &listener,
                &code_bg,
                "host_main",
                false,
                Some(1),
                Some(Duration::from_secs(10)),
                Duration::ZERO,
                MAX_SEEN_NONCES,
                &cfg_bg,
                &mut ks_bg,
                &stop_bg,
                |prompt| {
                    prompts.push(prompt.to_string());
                    true
                },
            )
            .unwrap();
            (ks_bg, prompts)
        });

        // 1. Attempting to re-link using `host_main` MUST be rejected!
        {
            let mut sock = TcpStream::connect(addr).unwrap();
            let init_host = PairInitPayload::build(
                &code,
                "host_main",
                Some("host_main".into()),
                Some(30560),
                Some(r#"{"hostname":"bad-host-spoof"}"#.into()),
                generate_nonce_32().unwrap(),
            );
            send_unauth_pair_frame(&mut sock, true, WireOp::PairInit, &init_host.encode().unwrap())
                .unwrap();
            let (op, rsp) = recv_unauth_pair_frame(&mut sock, false).unwrap().unwrap();
            assert_eq!(op, WireOp::ErrorRsp, "must never overwrite host_id");
            let err = accord_wire::ErrorRspPayload::decode(&rsp).unwrap();
            assert!(
                err.message.contains("[A-Za-z0-9_-]{1,64}"),
                "host-reserved error should mention allowed pattern: {}",
                err.message
            );
        }

        // 1b. Invalid island ID with spaces MUST be rejected with explicit [A-Za-z0-9_-]{1,64} rule!
        {
            let mut sock = TcpStream::connect(addr).unwrap();
            let init_bad = PairInitPayload::build(
                &code,
                "host_main",
                Some("Pixel 9 Pro".into()),
                Some(30560),
                Some(r#"{"hostname":"local"}"#.into()),
                generate_nonce_32().unwrap(),
            );
            send_unauth_pair_frame(&mut sock, true, WireOp::PairInit, &init_bad.encode().unwrap())
                .unwrap();
            let (op, rsp) = recv_unauth_pair_frame(&mut sock, false).unwrap().unwrap();
            assert_eq!(op, WireOp::ErrorRsp, "island id with spaces must be rejected");
            let err = accord_wire::ErrorRspPayload::decode(&rsp).unwrap();
            assert!(
                err.message.contains("[A-Za-z0-9_-]{1,64}"),
                "invalid island error must state allowed charset: {}",
                err.message
            );
        }

        // 2. Incoming peer at same worker_addr (127.0.0.1:30560) re-links worker_1 in-place!
        let nonce = generate_nonce_32().unwrap();
        {
            let mut sock = TcpStream::connect(addr).unwrap();
            let init = PairInitPayload::build(
                &code,
                "host_main",
                None,
                Some(30560),
                Some(r#"{"hostname":"new-mini"}"#.into()),
                nonce,
            );
            send_unauth_pair_frame(&mut sock, true, WireOp::PairInit, &init.encode().unwrap())
                .unwrap();
            let (op, rsp) = recv_unauth_pair_frame(&mut sock, false).unwrap().unwrap();
            assert_eq!(op, WireOp::PairAccept);
            let acc = PairAcceptPayload::decode(&rsp).unwrap();
            assert_eq!(acc.island_id, "worker_1");
            assert!(acc.verify_and_unmask(&code, &nonce).is_ok());
        }

        let (ks_after, prompts) = srv.join().unwrap();
        assert_eq!(prompts.len(), 1);
        assert!(
            prompts[0].contains("Re-link existing 'worker_1'"),
            "interactive relink prompt mismatch: {:?}",
            prompts
        );
        assert_eq!(ks_after.all_islands().len(), 1);
        let entry = &ks_after.all_islands()["worker_1"];
        assert_eq!(entry.slot_num, Some(7), "re-link must preserve existing slot_num");
        assert_eq!(entry.hostname.as_deref(), Some("new-mini"));
        assert_ne!(entry.secret_hex, old_sec, "re-link must rotate secret");

        let toml_after = fs::read_to_string(&cfg_path).unwrap();
        assert_eq!(
            toml_after.matches("[islands.worker_1]").count(),
            1,
            "re-link must replace section without duplicates:\n{toml_after}"
        );
        let norm = ClusterConfig::parse_accord_toml(&toml_after)
            .unwrap()
            .validate()
            .unwrap();
        assert_eq!(norm.islands["worker_1"].tune["max_chunk"], "256");

        match prev_home {
            Some(v) => unsafe { std::env::set_var("ACCORD_HOME", v) },
            None => unsafe { std::env::remove_var("ACCORD_HOME") },
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn pairing_security_gate_blocks_on_eof_interactively_and_proceeds_with_yes() {
        let mut out_eof = Vec::new();
        let mut empty_in = io::Cursor::new(b"" as &[u8]);
        let err = confirm_pairing_security_gate(false, &mut empty_in, &mut out_eof)
            .unwrap_err()
            .to_string();
        assert!(err.contains("EOF"), "expected EOF cancellation, got: {err}");
        let rendered_eof = String::from_utf8(out_eof).unwrap();
        assert!(rendered_eof.contains("[!] Security Notice:"));
        assert!(rendered_eof.contains("Press Enter to open pairing"));

        let mut out_enter = Vec::new();
        let mut enter_in = io::Cursor::new(b"\n" as &[u8]);
        confirm_pairing_security_gate(false, &mut enter_in, &mut out_enter).unwrap();
        assert!(String::from_utf8(out_enter).unwrap().contains("[!] Security Notice:"));

        let mut out_yes = Vec::new();
        let mut empty_in_yes = io::Cursor::new(b"" as &[u8]);
        confirm_pairing_security_gate(true, &mut empty_in_yes, &mut out_yes).unwrap();
        let rendered_yes = String::from_utf8(out_yes).unwrap();
        assert!(rendered_yes.contains("[!] Security Notice:"));
        assert!(!rendered_yes.contains("Press Enter to open pairing"));
    }

    #[test]
    fn worker_join_cmd_omits_group_flag_for_one_to_one_pairing() {
        let ip: IpAddr = "192.0.2.42".parse().unwrap();
        assert_eq!(
            format_worker_join_cmd(ip, 30551, "ABCD-EFGH"),
            "accord link into 192.0.2.42:30551 ABCD-EFGH"
        );
    }

    #[test]
    fn port_conflict_handoff_stops_same_port_agent_and_skips_other_ports() {
        let dir = std::env::temp_dir().join(format!(
            "accord_link_port_handoff_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let shutdown = Arc::new(AtomicBool::new(false));
        let srv = crate::run_state::LocalControlServer::start_for_agent_in(
            &dir,
            "0.0.0.0:30550".to_string(),
            vec!["host_main".to_string()],
            Arc::clone(&shutdown),
        )
        .unwrap();

        // Different port: MUST NOT stop the running agent.
        assert!(
            !stop_existing_agent_on_same_port_in(
                &dir,
                "0.0.0.0:30599".parse().unwrap(),
                Duration::from_millis(200),
            )
            .unwrap()
        );
        assert!(!shutdown.load(Ordering::SeqCst));

        // Same port: sends authenticated STOP via control socket, setting shutdown flag!
        assert!(
            stop_existing_agent_on_same_port_in(
                &dir,
                "0.0.0.0:30550".parse().unwrap(),
                Duration::from_millis(200),
            )
            .unwrap()
        );
        assert!(shutdown.load(Ordering::SeqCst));

        drop(srv);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn link_into_rejects_invalid_island_id_before_connecting() {
        let tmp_cache = std::env::temp_dir().join(format!(
            "accord_link_into_bad_id_{}",
            std::process::id()
        ));
        let err = join_host_from_worker_inprocess(
            "127.0.0.1:30551",
            "ABCD-EFGH",
            Some("My Phone!"),
            30550,
            &tmp_cache,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("[A-Za-z0-9_-]{1,64}"),
            "expected explicit allowed character rule, got: {err}"
        );
    }

    #[test]
    fn run_link_into_rejects_invalid_island_id_without_creating_cache_dir() {
        let _guard = crate::ux_e2e_tests::ACCORD_HOME_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let root = std::env::temp_dir().join(format!(
            "accord_link_into_no_side_effect_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let prev_home = std::env::var_os("ACCORD_HOME");
        // SAFETY: serialized by ACCORD_HOME_LOCK.
        unsafe { std::env::set_var("ACCORD_HOME", &root) };

        let err = run_link_into(LinkIntoArgs {
            target: "127.0.0.1:1".to_string(),
            code: Some("000000".to_string()),
            island: Some("bad id!".to_string()),
            bind: "0.0.0.0:30550".parse().unwrap(),
            stage_port: None,
            expert_port: None,
            cache_dir: None,
            engine_bin: None,
            retry_secs: 1,
        })
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("[A-Za-z0-9_-]{1,64}"),
            "expected explicit allowed character rule, got: {err}"
        );
        assert!(
            !root.exists(),
            "invalid --island must not create ACCORD_HOME or cache dir: {}",
            root.display()
        );

        let explicit_cache = root.join("explicit_cache");
        let err_explicit = run_link_into(LinkIntoArgs {
            target: "127.0.0.1:1".to_string(),
            code: Some("000000".to_string()),
            island: Some("bad id!".to_string()),
            bind: "0.0.0.0:30550".parse().unwrap(),
            stage_port: None,
            expert_port: None,
            cache_dir: Some(explicit_cache.clone()),
            engine_bin: None,
            retry_secs: 1,
        })
        .unwrap_err()
        .to_string();
        assert!(err_explicit.contains("[A-Za-z0-9_-]{1,64}"));
        assert!(
            !explicit_cache.exists(),
            "invalid --island must not create explicit --cache-dir"
        );

        match prev_home {
            Some(v) => unsafe { std::env::set_var("ACCORD_HOME", v) },
            None => unsafe { std::env::remove_var("ACCORD_HOME") },
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn failed_attempts_are_cumulative_across_success_and_nonce_table_is_bounded() {
        let _guard = crate::ux_e2e_tests::ACCORD_HOME_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let root = std::env::temp_dir().join(format!(
            "accord_link_cumul_nonce_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let cfg_path = root.join("cluster.toml");
        fs::write(
            &cfg_path,
            "[cluster]\nhost = \"host_main\"\nleader = \"host_main.gpu1\"\n\
             [islands.host_main]\naddress = \"127.0.0.1:30550\"\n\
             [islands.host_main.units]\ngpu1_vram = { use = true, budget = \"8GiB\" }\n",
        )
        .unwrap();
        let prev_home = std::env::var_os("ACCORD_HOME");
        // SAFETY: serialized by ACCORD_HOME_LOCK.
        unsafe { std::env::set_var("ACCORD_HOME", &root) };

        // 1. Four failures + one valid pair + one more failure MUST lock out at 5 total failures.
        let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
        l1.set_nonblocking(true).unwrap();
        let addr1 = l1.local_addr().unwrap();
        let code1 = generate_pair_code().unwrap();
        let code1_bg = code1.clone();
        let cfg1_bg = cfg_path.clone();
        let stop1 = Arc::new(AtomicBool::new(false));
        let stop1_bg = Arc::clone(&stop1);
        let srv1 = std::thread::spawn(move || {
            let mut ks = HostKeystore::new("host_main");
            accept_link_loop(
                &l1,
                &code1_bg,
                "host_main",
                true,
                None,
                Some(Duration::from_secs(10)),
                Duration::ZERO,
                &cfg1_bg,
                &mut ks,
                &stop1_bg,
            )
        });
        for _ in 0..(MAX_LINK_FAILED_ATTEMPTS - 1) {
            let mut sock = TcpStream::connect(addr1).unwrap();
            let bad = PairInitPayload::build(
                "0000-0000",
                "host_main",
                None,
                Some(30550),
                None,
                generate_nonce_32().unwrap(),
            );
            send_unauth_pair_frame(&mut sock, true, WireOp::PairInit, &bad.encode().unwrap())
                .unwrap();
            let (op, _) = recv_unauth_pair_frame(&mut sock, false).unwrap().unwrap();
            assert_eq!(op, WireOp::ErrorRsp);
        }
        {
            let mut sock = TcpStream::connect(addr1).unwrap();
            let ok_init = PairInitPayload::build(
                &code1,
                "host_main",
                Some("worker_ok".into()),
                Some(30561),
                Some(r#"{"hostname":"ok-box"}"#.into()),
                generate_nonce_32().unwrap(),
            );
            send_unauth_pair_frame(&mut sock, true, WireOp::PairInit, &ok_init.encode().unwrap())
                .unwrap();
            let (op, _) = recv_unauth_pair_frame(&mut sock, false).unwrap().unwrap();
            assert_eq!(op, WireOp::PairAccept);
        }
        {
            let mut sock = TcpStream::connect(addr1).unwrap();
            let bad5 = PairInitPayload::build(
                "1111-1111",
                "host_main",
                None,
                Some(30550),
                None,
                generate_nonce_32().unwrap(),
            );
            send_unauth_pair_frame(&mut sock, true, WireOp::PairInit, &bad5.encode().unwrap())
                .unwrap();
            let (op, _) = recv_unauth_pair_frame(&mut sock, false).unwrap().unwrap();
            assert_eq!(op, WireOp::ErrorRsp);
        }
        let lock_err = srv1.join().unwrap().unwrap_err().to_string();
        assert!(
            lock_err.contains("locked out"),
            "5th cumulative failure after a success must still trigger lockout: {lock_err}"
        );

        // 2. Nonce table cap closes listener cleanly when capacity is reached.
        let l2 = TcpListener::bind("127.0.0.1:0").unwrap();
        l2.set_nonblocking(true).unwrap();
        let addr2 = l2.local_addr().unwrap();
        let code2 = generate_pair_code().unwrap();
        let code2_bg = code2.clone();
        let cfg2_bg = cfg_path.clone();
        let stop2 = Arc::new(AtomicBool::new(false));
        let stop2_bg = Arc::clone(&stop2);
        let srv2 = std::thread::spawn(move || {
            let mut ks = HostKeystore::new("host_main");
            accept_link_loop_with_confirm(
                &l2,
                &code2_bg,
                "host_main",
                true,
                None,
                Some(Duration::from_secs(10)),
                Duration::ZERO,
                2,
                &cfg2_bg,
                &mut ks,
                &stop2_bg,
                |_| true,
            )
        });
        for i in 0..2 {
            let mut sock = TcpStream::connect(addr2).unwrap();
            let init = PairInitPayload::build(
                &code2,
                "host_main",
                Some(format!("cap_worker_{i}")),
                Some(30570 + i as u16),
                None,
                generate_nonce_32().unwrap(),
            );
            send_unauth_pair_frame(&mut sock, true, WireOp::PairInit, &init.encode().unwrap())
                .unwrap();
            let (op, _) = recv_unauth_pair_frame(&mut sock, false).unwrap().unwrap();
            assert_eq!(op, WireOp::PairAccept);
        }
        {
            let mut sock = TcpStream::connect(addr2).unwrap();
            let init3 = PairInitPayload::build(
                &code2,
                "host_main",
                Some("cap_worker_2".into()),
                Some(30572),
                None,
                generate_nonce_32().unwrap(),
            );
            send_unauth_pair_frame(&mut sock, true, WireOp::PairInit, &init3.encode().unwrap())
                .unwrap();
            let (op, _) = recv_unauth_pair_frame(&mut sock, false).unwrap().unwrap();
            assert_eq!(op, WireOp::ErrorRsp);
        }
        let cap_err = srv2.join().unwrap().unwrap_err().to_string();
        assert!(
            cap_err.contains("nonce table capacity"),
            "expected nonce cap error, got: {cap_err}"
        );

        match prev_home {
            Some(v) => unsafe { std::env::set_var("ACCORD_HOME", v) },
            None => unsafe { std::env::remove_var("ACCORD_HOME") },
        }
        let _ = fs::remove_dir_all(&root);
    }
}
