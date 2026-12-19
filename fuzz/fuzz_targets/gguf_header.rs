//! `cargo-fuzz` target for `accord-gguf` shard header parsing and validators.
//!
//! - **Inputs**: Arbitrary byte slices supplied by libFuzzer representing candidate GGUF
//!   headers, metadata keys, tensor names, and dimensions.
//! - **Outputs**: Exercises `parse_shard_header` (via a per-PID temporary file), `sha256_bytes`,
//!   and header/tensor grammar checks without panics or OOMs.
//! - **Invariants**: Oversized counts, malformed strings, invalid alignment, and overflow
//!   dimensions must return `Err` cleanly within the header memory budget.

#![no_main]

use accord_gguf::{
    align_up, classify_shard_tensor, ggml_type_layout, parse_block_index,
    parse_block_index_checked, parse_shard_header, sha256_bytes, tensor_byte_size,
    validate_alignment, validate_gguf_key, validate_tensor_name,
};
use libfuzzer_sys::fuzz_target;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const MAX_FUZZ_FILE_BYTES: usize = 1024 * 1024;

fn probe_file_path() -> &'static Path {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| {
        let base = if cfg!(target_os = "linux") && Path::new("/dev/shm").is_dir() {
            PathBuf::from("/dev/shm")
        } else {
            std::env::temp_dir()
        };
        base.join(format!("accord_gguf_fuzz_{}.gguf", std::process::id()))
    })
    .as_path()
}

fuzz_target!(|data: &[u8]| {
    let mut parsed_shard = None;
    if data.len() <= MAX_FUZZ_FILE_BYTES {
        let path = probe_file_path();
        if std::fs::write(path, data).is_ok() {
            if let Ok(shard) = parse_shard_header(path) {
                parsed_shard = Some(shard);
            }
        }
    }

    let _ = sha256_bytes(data);

    if let Ok(text) = std::str::from_utf8(data) {
        let _ = validate_gguf_key(text);
        let _ = validate_tensor_name(text);
        let _ = parse_block_index_checked(text);
        let _ = parse_block_index(text);
        if let Some(ref shard) = parsed_shard {
            let _ = classify_shard_tensor(std::slice::from_ref(shard), text);
        } else {
            let _ = classify_shard_tensor(&[], text);
        }
    }

    if data.len() >= 12 {
        let ggml_type = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        let _ = ggml_type_layout(ggml_type);
        let align = u64::from_le_bytes([
            data[4], data[5], data[6], data[7], data[8], data[9], data[10], data[11],
        ]);
        let _ = validate_alignment(align);
        let _ = align_up(data.len() as u64, align);

        let mut dims = Vec::new();
        for chunk in data[12..].chunks_exact(8).take(5) {
            dims.push(u64::from_le_bytes(chunk.try_into().unwrap()));
        }
        let _ = tensor_byte_size(&dims, ggml_type);
    }
});
