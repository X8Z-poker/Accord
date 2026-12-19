//! Subprocess integration tests invoking the real compiled `accord` binary (`CARGO_BIN_EXE_accord`)
//! for the ACRD-103 5+1 CLI (`setup`, `link`, `up`, `status`, `doctor`, `model`, hidden `dev`).

use accord_gguf::{compute_file_sha256, inspect_model};
use std::path::{Path, PathBuf};
use std::process::Command;

fn accord_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_accord"))
}

fn build_complete_tiny_gguf(path: &Path, n_layers: usize, fill_offset: u8) {
    let mut out = Vec::new();
    let write_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };

    let mut names = vec!["token_embd.weight".to_string(), "output_norm.weight".to_string()];
    for l in 0..n_layers {
        names.push(format!("blk.{l}.attn_q.weight"));
        names.push(format!("blk.{l}.ffn_gate.weight"));
    }

    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(names.len() as u64).to_le_bytes());
    out.extend_from_slice(&3u64.to_le_bytes());

    write_str(&mut out, "general.architecture");
    out.extend_from_slice(&8u32.to_le_bytes());
    write_str(&mut out, "qwen3moe");

    write_str(&mut out, "qwen3moe.block_count");
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&(n_layers as u32).to_le_bytes());

    write_str(&mut out, "qwen3moe.embedding_length");
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&64u32.to_le_bytes());

    let mut off = 0u64;
    for name in &names {
        write_str(&mut out, name);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&32u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
        off += 128;
    }
    let data_base = out.len().next_multiple_of(32);
    out.resize(data_base, 0);
    for (idx, _) in names.iter().enumerate() {
        out.extend_from_slice(&vec![fill_offset.wrapping_add(idx as u8).wrapping_add(1); 128]);
    }
    std::fs::write(path, out).unwrap();
}

#[test]
fn bin_model_inspect_digest_match_and_slice_overwrite() {
    let dir = std::env::temp_dir().join(format!("accord_bin_slice_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let model_a = dir.join("model_a.gguf");
    let model_b = dir.join("model_b.gguf");
    build_complete_tiny_gguf(&model_a, 4, 0x10);
    build_complete_tiny_gguf(&model_b, 4, 0x70);

    let sha_a: String = compute_file_sha256(&model_a)
        .unwrap()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();

    let ok = Command::new(accord_bin())
        .args(["model", "inspect", model_a.to_str().unwrap(), "--expect-sha256", &sha_a])
        .output()
        .unwrap();
    assert!(ok.status.success(), "model inspect failed: {}", String::from_utf8_lossy(&ok.stderr));
    let stdout = String::from_utf8_lossy(&ok.stdout);
    assert!(stdout.contains(&sha_a), "stdout: {stdout}");

    let bad = Command::new(accord_bin())
        .args(["model", "inspect", model_a.to_str().unwrap(), "--expect-sha256", &"0".repeat(64)])
        .output()
        .unwrap();
    assert!(!bad.status.success(), "model inspect mismatch must exit non-zero");

    let tail_out = dir.join("tail.gguf");
    let s1 = Command::new(accord_bin())
        .args([
            "model",
            "slice",
            "-m",
            model_a.to_str().unwrap(),
            "--first-layer",
            "2",
            "--end-layer",
            "4",
            "--role",
            "tail",
            "-o",
            tail_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(s1.status.success(), "initial tail slice failed: {}", String::from_utf8_lossy(&s1.stderr));
    let hash_before = compute_file_sha256(&tail_out).unwrap();

    let no_ov = Command::new(accord_bin())
        .args([
            "model",
            "slice",
            "-m",
            model_b.to_str().unwrap(),
            "--first-layer",
            "2",
            "--end-layer",
            "4",
            "--role",
            "tail",
            "-o",
            tail_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!no_ov.status.success(), "slice without --overwrite must fail");
    assert_eq!(compute_file_sha256(&tail_out).unwrap(), hash_before);

    let ov = Command::new(accord_bin())
        .args([
            "model",
            "slice",
            "-m",
            model_b.to_str().unwrap(),
            "--first-layer",
            "2",
            "--end-layer",
            "4",
            "--role",
            "tail",
            "-o",
            tail_out.to_str().unwrap(),
            "--overwrite",
        ])
        .output()
        .unwrap();
    assert!(ov.status.success(), "slice --overwrite failed: {}", String::from_utf8_lossy(&ov.stderr));
    let hash_after = compute_file_sha256(&tail_out).unwrap();
    assert_ne!(hash_before, hash_after);

    let (_, tail_shards) = inspect_model(&tail_out).unwrap();
    let names: Vec<&str> = tail_shards[0].tensors.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "token_embd.weight",
            "output_norm.weight",
            "blk.2.attn_q.weight",
            "blk.2.ffn_gate.weight",
            "blk.3.attn_q.weight",
            "blk.3.ffn_gate.weight",
        ]
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bin_dry_run_json_malformed_env_redaction_and_dev_agent_handoff() {
    let dir = std::env::temp_dir().join(format!("accord_bin_handoff_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let home = dir.join("home");
    std::fs::create_dir_all(&home).unwrap();

    let example_cfg = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("examples")
        .join("cluster.toml");

    // 1. `accord up --dry-run` works cleanly with isolated ACCORD_HOME and cleared env.
    let dry = Command::new(accord_bin())
        .env("ACCORD_HOME", &home)
        .env_remove("ACCORD_API_KEY")
        .env_remove("ACCORD_CLUSTER_SECRET")
        .args(["up", "-c", example_cfg.to_str().unwrap(), "--dry-run"])
        .output()
        .unwrap();
    assert!(dry.status.success(), "up --dry-run failed: {}", String::from_utf8_lossy(&dry.stderr));
    let v: serde_json::Value = serde_json::from_slice(&dry.stdout).unwrap();
    assert_eq!(v["mode"], "up_dry_run");
    assert_eq!(v["checks_performed"]["local_hardware_probed"], true);
    assert_eq!(v["checks_performed"]["source_cache_overlap_checked"], true);
    assert!(v["local_hardware"]["ram_total_bytes"].as_u64().unwrap() > 0);

    // 2. Empty and malformed default `ACCORD_API_KEY` fail closed with ZERO marker leakage!
    for bad_val in ["", "SYNTHETIC_SECRET_MARKER with space"] {
        let out = Command::new(accord_bin())
            .env("ACCORD_HOME", &home)
            .env("ACCORD_API_KEY", bad_val)
            .env_remove("ACCORD_CLUSTER_SECRET")
            .args(["up", "-c", example_cfg.to_str().unwrap(), "--dry-run"])
            .output()
            .unwrap();
        assert!(!out.status.success(), "malformed ACCORD_API_KEY must fail closed");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !stderr.contains("SYNTHETIC_SECRET_MARKER"),
            "stderr leaked secret marker: {stderr}"
        );
    }

    // 3. Non-loopback `accord dev agent` with cleared env hits exact non-loopback auth guard.
    let rem_err = Command::new(accord_bin())
        .env("ACCORD_HOME", &home)
        .env_remove("ACCORD_CLUSTER_SECRET")
        .args(["dev", "agent", "--bind", "192.0.2.30:30552", "--dry-run"])
        .output()
        .unwrap();
    assert!(!rem_err.status.success());
    let rem_stderr = String::from_utf8_lossy(&rem_err.stderr);
    assert!(rem_stderr.contains("non-loopback"), "expected non-loopback guard: {rem_stderr}");

    // 4. Supervised child launch via hidden `accord dev agent` hands off `--secret-file` via
    //    `ACCORD_EDGE_SECRET_FILE` with zero raw secret in child argv.
    let secret_file = dir.join("selected.key");
    let captured_out = dir.join("captured.txt");
    std::fs::write(&secret_file, "SELECTED_HANDOFF_SECRET_42\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&secret_file, std::fs::Permissions::from_mode(0o600)).unwrap();
    }

    let helper_script = dir.join("check_handoff.py");
    let py_code = format!(
        "import os, sys, pathlib\nassert 'ACCORD_EDGE_SECRET' not in os.environ\nassert 'ACCORD_CLUSTER_SECRET' not in os.environ\nassert 'ACCORD_API_KEY' not in os.environ\np = os.environ['ACCORD_EDGE_SECRET_FILE']\nval = pathlib.Path(p).read_text(encoding='utf-8').strip()\npathlib.Path(r'{}').write_text(val + '\\n' + ' '.join(sys.argv), encoding='utf-8')\n",
        captured_out.display()
    );
    std::fs::write(&helper_script, py_code).unwrap();

    #[cfg(windows)]
    let wrapper_bin = {
        let bat = dir.join("fake_engine.cmd");
        let bat_body = format!("@echo off\r\npython \"{}\" %*\r\n", helper_script.display());
        std::fs::write(&bat, bat_body).unwrap();
        bat
    };
    #[cfg(unix)]
    let wrapper_bin = {
        use std::os::unix::fs::PermissionsExt;
        let sh = dir.join("fake_engine.sh");
        let sh_body = format!("#!/bin/sh\nexec python3 \"{}\" \"$@\"\n", helper_script.display());
        std::fs::write(&sh, sh_body).unwrap();
        std::fs::set_permissions(&sh, std::fs::Permissions::from_mode(0o700)).unwrap();
        sh
    };

    let sup = Command::new(accord_bin())
        .env("ACCORD_HOME", &home)
        .env("ACCORD_EDGE_SECRET", "AMBIENT_WRONG_SECRET")
        .env("ACCORD_CLUSTER_SECRET", "AMBIENT_MASTER_SECRET_MUST_NOT_LEAK")
        .env("ACCORD_API_KEY", "AMBIENT_API_KEY_MUST_NOT_LEAK")
        .args([
            "dev",
            "agent",
            "--bind",
            "127.0.0.1:30552",
            "--island",
            "edge_minipc",
            "--engine-bin",
            wrapper_bin.to_str().unwrap(),
            "--secret-file",
            secret_file.to_str().unwrap(),
            "--engine-arg",
            "--role",
            "--engine-arg",
            "tail",
        ])
        .output()
        .unwrap();
    assert!(
        sup.status.success(),
        "supervised dev agent handoff failed: stdout={} stderr={}",
        String::from_utf8_lossy(&sup.stdout),
        String::from_utf8_lossy(&sup.stderr)
    );
    let captured = std::fs::read_to_string(&captured_out).unwrap();
    let mut lines = captured.lines();
    assert_eq!(lines.next().unwrap(), "SELECTED_HANDOFF_SECRET_42");
    let argv_line = lines.next().unwrap();
    assert!(argv_line.contains("accord-worker"));
    assert!(!argv_line.contains("SELECTED_HANDOFF_SECRET_42"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bin_setup_status_doctor_and_model_ls_isolated_accord_home() {
    let dir = std::env::temp_dir().join(format!("accord_bin_setup_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let home = dir.join("accord_home");
    std::fs::create_dir_all(&home).unwrap();

    // 1. `accord setup --non-interactive` writes local.toml and groups/default.toml.
    let setup = Command::new(accord_bin())
        .env("ACCORD_HOME", &home)
        .args(["setup", "--non-interactive"])
        .output()
        .unwrap();
    assert!(setup.status.success(), "setup failed: {}", String::from_utf8_lossy(&setup.stderr));
    assert!(home.join("local.toml").is_file());
    let setup_stdout = String::from_utf8_lossy(&setup.stdout);
    if setup_stdout.contains("No local GPU/APU detected; skipped Host group config synthesis") {
        assert!(!home.join("groups").join("default.toml").exists());
    } else {
        assert!(home.join("groups").join("default.toml").is_file());
    }

    // 2. `accord status --local --json` reports local machine RAM and [local] settings.
    let status = Command::new(accord_bin())
        .env("ACCORD_HOME", &home)
        .args(["status", "--local", "--json"])
        .output()
        .unwrap();
    assert!(status.status.success(), "status failed: {}", String::from_utf8_lossy(&status.stderr));
    let sv: serde_json::Value = serde_json::from_slice(&status.stdout).unwrap();
    assert_eq!(sv["local_engine"], "auto");
    assert!(sv["local_ram_total"].as_u64().unwrap() > 0);

    // 3. `accord doctor --json` validates local.toml + default.toml cleanly.
    let doctor = Command::new(accord_bin())
        .env("ACCORD_HOME", &home)
        .args(["doctor", "--json"])
        .output()
        .unwrap();
    assert!(doctor.status.success(), "doctor failed: {}", String::from_utf8_lossy(&doctor.stderr));

    // 4. `accord model ls --json` returns clean JSON array.
    let mls = Command::new(accord_bin())
        .env("ACCORD_HOME", &home)
        .args(["model", "ls", "--json"])
        .output()
        .unwrap();
    assert!(mls.status.success(), "model ls failed: {}", String::from_utf8_lossy(&mls.stderr));
    let mv: serde_json::Value = serde_json::from_slice(&mls.stdout).unwrap();
    assert!(mv.is_array());

    // 5. Legacy top-level commands (`init`, `agent`, `add`, `check-config`) are removed.
    for old in ["init", "agent", "add", "check-config"] {
        let out = Command::new(accord_bin())
            .env("ACCORD_HOME", &home)
            .args([old])
            .output()
            .unwrap();
        assert!(!out.status.success(), "legacy command `{old}` should be removed");
    }

    let _ = std::fs::remove_dir_all(&dir);
}
