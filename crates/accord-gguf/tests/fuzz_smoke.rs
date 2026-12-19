//! Deterministic zero-dependency fuzz/mutation smoke suite for `accord-gguf`.
//!
//! Hammers GGUF v2/v3 header parsing, model and draft inspection, tensor layout
//! arithmetic, alignment checks, streaming SHA-256 over `std::io::Cursor`, and
//! identifier validators with adversarial OOM bombs, overflow dims, bogus value
//! types, truncations, and seed-mutated images to guarantee zero panics (`< 1s`).

use accord_gguf::{
    DEFAULT_ALIGNMENT, MAX_ALIGNMENT, MAX_HEADER_BYTES, align_up, classify_shard_tensor,
    compute_reader_size_and_sha256, ggml_type_layout, inspect_draft_gguf_verified, inspect_model,
    parse_block_index, parse_block_index_checked, parse_shard_header, sha256_bytes,
    tensor_byte_size, validate_alignment, validate_gguf_key, validate_tensor_name,
};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "accord_gguf_fuzz_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }
    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let b = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&b[..chunk.len()]);
        }
    }
}

fn push_str(out: &mut Vec<u8>, s: &[u8]) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s);
}

fn build_valid_trunk_seed() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&4u64.to_le_bytes()); // 4 tensors
    out.extend_from_slice(&3u64.to_le_bytes()); // 3 KVs

    push_str(&mut out, b"general.architecture");
    out.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut out, b"qwen3moe");

    push_str(&mut out, b"qwen3moe.block_count");
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());

    push_str(&mut out, b"qwen3moe.embedding_length");
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&2048u32.to_le_bytes());

    for (idx, name) in [
        b"token_embd.weight".as_slice(),
        b"output_norm.weight".as_slice(),
        b"blk.0.attn_q.weight".as_slice(),
        b"blk.0.ffn_gate_exps.weight".as_slice(),
    ]
    .iter()
    .enumerate()
    {
        push_str(&mut out, name);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&32u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&((idx as u64) * 128).to_le_bytes());
    }

    let aligned = align_up(out.len() as u64, DEFAULT_ALIGNMENT).unwrap() as usize;
    out.resize(aligned, 0);
    out.extend_from_slice(&vec![0u8; 512]);
    out
}

fn build_valid_draft_seed() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&2u64.to_le_bytes());

    push_str(&mut out, b"dflash.selector_rank");
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&32u32.to_le_bytes());

    push_str(&mut out, b"dflash.target_layers");
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&2u64.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes());

    push_str(&mut out, b"dflash.fc.weight");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&32u64.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());

    let aligned = align_up(out.len() as u64, DEFAULT_ALIGNMENT).unwrap() as usize;
    out.resize(aligned, 0);
    out.extend_from_slice(&vec![0u8; 128]);
    out
}

fn build_rich_v3_and_v2_seeds() -> (Vec<u8>, Vec<u8>) {
    // Rich v3 header: explicit alignment, bool, string array, Q8_0 tensor.
    let mut v3 = Vec::new();
    v3.extend_from_slice(b"GGUF");
    v3.extend_from_slice(&3u32.to_le_bytes());
    v3.extend_from_slice(&1u64.to_le_bytes());
    v3.extend_from_slice(&4u64.to_le_bytes());

    push_str(&mut v3, b"general.architecture");
    v3.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut v3, b"qwen3moe");

    push_str(&mut v3, b"general.alignment");
    v3.extend_from_slice(&4u32.to_le_bytes());
    v3.extend_from_slice(&32u32.to_le_bytes());

    push_str(&mut v3, b"qwen3moe.use_bias");
    v3.extend_from_slice(&7u32.to_le_bytes());
    v3.push(1);

    push_str(&mut v3, b"tokenizer.ggml.tokens");
    v3.extend_from_slice(&9u32.to_le_bytes());
    v3.extend_from_slice(&8u32.to_le_bytes());
    v3.extend_from_slice(&2u64.to_le_bytes());
    push_str(&mut v3, b"a");
    push_str(&mut v3, b"b");

    push_str(&mut v3, b"blk.0.attn_q.weight");
    v3.extend_from_slice(&1u32.to_le_bytes());
    v3.extend_from_slice(&32u64.to_le_bytes());
    v3.extend_from_slice(&8u32.to_le_bytes()); // Q8_0 (34 B)
    v3.extend_from_slice(&0u64.to_le_bytes());

    let aligned = align_up(v3.len() as u64, DEFAULT_ALIGNMENT).unwrap() as usize;
    v3.resize(aligned + 64, 0x2A);

    // Metadata-only v2 shard (`n_tensors == 0`).
    let mut v2 = Vec::new();
    v2.extend_from_slice(b"GGUF");
    v2.extend_from_slice(&2u32.to_le_bytes());
    v2.extend_from_slice(&0u64.to_le_bytes());
    v2.extend_from_slice(&2u64.to_le_bytes());

    push_str(&mut v2, b"general.architecture");
    v2.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut v2, b"llama");

    push_str(&mut v2, b"llama.rope_freq_base");
    v2.extend_from_slice(&6u32.to_le_bytes());
    v2.extend_from_slice(&10_000.0f32.to_bits().to_le_bytes());

    (v3, v2)
}

#[test]
fn fuzz_smoke_gguf_header_oom_bombs_and_seed_mutations() {
    let td = TempDirGuard::new("hdr");
    let path = td.path().join("fuzz_target.gguf");
    let trunk_seed = build_valid_trunk_seed();
    let draft_seed = build_valid_draft_seed();
    let (rich_v3_seed, v2_meta_seed) = build_rich_v3_and_v2_seeds();

    // Sanity: unmutated seeds parse cleanly.
    fs::write(&path, &trunk_seed).unwrap();
    assert!(parse_shard_header(&path).is_ok());
    assert!(inspect_model(&path).is_ok());
    fs::write(&path, &draft_seed).unwrap();
    assert!(inspect_draft_gguf_verified(&path).is_ok());
    fs::write(&path, &rich_v3_seed).unwrap();
    assert!(parse_shard_header(&path).is_ok());
    fs::write(&path, &v2_meta_seed).unwrap();
    assert!(parse_shard_header(&path).is_ok());

    // Prefix truncations across valid header boundaries must fail cleanly.
    for cut in [0usize, 1, 3, 4, 8, 16, 23, 24, 32, 64, 128] {
        fs::write(&path, &rich_v3_seed[..cut]).unwrap();
        assert!(
            parse_shard_header(&path).is_err(),
            "truncated GGUF header at len {cut} must return Err"
        );
    }

    // Explicit adversarial OOM / overflow / structural corruption bombs (ALL must return Err).
    let mut bombs: Vec<Vec<u8>> = Vec::new();
    // 1. Empty & short files
    bombs.push(vec![]);
    bombs.push(b"GGU".to_vec());
    // 2. Bad magic & unsupported versions
    bombs.push(
        b"NOPE\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
            .to_vec(),
    );
    for bad_ver in [0u32, 1, 4, u32::MAX] {
        let mut v = b"GGUF".to_vec();
        v.extend_from_slice(&bad_ver.to_le_bytes());
        v.extend_from_slice(&[0u8; 16]);
        bombs.push(v);
    }
    // 3. Huge tensor_count / kv_count OOM bombs (`u64::MAX`, `u32::MAX`, `1 << 40`)
    for (tc, kc) in [
        (u64::MAX, 0u64),
        (0, u64::MAX),
        (u32::MAX as u64, u32::MAX as u64),
        (1 << 40, 1 << 40),
    ] {
        let mut v = b"GGUF".to_vec();
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&tc.to_le_bytes());
        v.extend_from_slice(&kc.to_le_bytes());
        bombs.push(v);
    }
    // 4. Huge KV key length bomb (`MAX_HEADER_BYTES + 1` and `u64::MAX`)
    for klen in [MAX_HEADER_BYTES + 1, u64::MAX] {
        let mut v = b"GGUF".to_vec();
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&0u64.to_le_bytes());
        v.extend_from_slice(&1u64.to_le_bytes());
        v.extend_from_slice(&klen.to_le_bytes());
        bombs.push(v);
    }
    // 5. Huge array length bombs (fixed + string array), huge string len, and deeply nested array
    for (vtype, tail) in [
        (
            9u32,
            [4u32.to_le_bytes().as_slice(), u64::MAX.to_le_bytes().as_slice()].concat(),
        ),
        (
            9u32,
            [8u32.to_le_bytes().as_slice(), u64::MAX.to_le_bytes().as_slice()].concat(),
        ),
        (8u32, u64::MAX.to_le_bytes().to_vec()),
    ] {
        let mut v = b"GGUF".to_vec();
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&0u64.to_le_bytes());
        v.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut v, b"evil.arr");
        v.extend_from_slice(&vtype.to_le_bytes());
        v.extend_from_slice(&tail);
        bombs.push(v);
    }
    {
        let mut v = b"GGUF".to_vec();
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&0u64.to_le_bytes());
        v.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut v, b"evil.nest");
        for _ in 0..64 {
            v.extend_from_slice(&9u32.to_le_bytes()); // ARRAY of ARRAY
            v.extend_from_slice(&9u32.to_le_bytes());
            v.extend_from_slice(&1u64.to_le_bytes());
        }
        bombs.push(v);
    }
    // 6. Invalid bool value (2), unknown KV value types (13, 99, u32::MAX), and ndim = u32::MAX
    for (vtype, tail) in [
        (7u32, vec![2u8]),
        (13u32, vec![0u8; 8]),
        (99u32, vec![0u8; 8]),
        (u32::MAX, vec![0u8; 8]),
    ] {
        let mut v = b"GGUF".to_vec();
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&0u64.to_le_bytes());
        v.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut v, b"evil.val");
        v.extend_from_slice(&vtype.to_le_bytes());
        v.extend_from_slice(&tail);
        bombs.push(v);
    }
    {
        let mut v = b"GGUF".to_vec();
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&1u64.to_le_bytes());
        v.extend_from_slice(&0u64.to_le_bytes());
        push_str(&mut v, b"tok.weight");
        v.extend_from_slice(&u32::MAX.to_le_bytes());
        v.extend_from_slice(&[0u8; 32]);
        bombs.push(v);
    }

    for (idx, bomb) in bombs.iter().enumerate() {
        fs::write(&path, bomb).unwrap();
        assert!(
            parse_shard_header(&path).is_err(),
            "adversarial GGUF bomb #{idx} must return Err"
        );
    }

    // Seed-mutated + random GGUF fuzzing reusing the same temp file (< 1s total).
    let mut rng = SplitMix64::new(0x660F_F055_0001_0001);
    for i in 0..150 {
        let mut buf = match i % 5 {
            0 => trunk_seed.clone(),
            1 => draft_seed.clone(),
            2 => rich_v3_seed.clone(),
            3 => v2_meta_seed.clone(),
            _ => {
                let len = rng.gen_range(256);
                let mut raw = vec![0u8; len];
                rng.fill_bytes(&mut raw);
                if raw.len() >= 8 && i % 10 == 4 {
                    raw[0..4].copy_from_slice(b"GGUF");
                    raw[4..8].copy_from_slice(&3u32.to_le_bytes());
                }
                raw
            }
        };
        if i % 5 != 4 {
            match rng.gen_range(6) {
                0 if !buf.is_empty() => buf.truncate(rng.gen_range(buf.len())),
                1 if !buf.is_empty() => {
                    for _ in 0..(1 + rng.gen_range(4)) {
                        let p = rng.gen_range(buf.len());
                        buf[p] ^= (rng.next_u64() as u8).max(1);
                    }
                }
                2 if buf.len() >= 8 => {
                    let p = rng.gen_range(buf.len() - 7);
                    buf[p..p + 8].copy_from_slice(&u64::MAX.to_le_bytes());
                }
                3 if buf.len() >= 4 => {
                    let p = rng.gen_range(buf.len() - 3);
                    buf[p..p + 4].copy_from_slice(&u32::MAX.to_le_bytes());
                }
                4 if buf.len() >= 24 => {
                    let field_off = if rng.next_u64() % 2 == 0 { 8 } else { 16 };
                    let bomb = if rng.next_u64() % 2 == 0 {
                        u64::MAX
                    } else {
                        u32::MAX as u64
                    };
                    buf[field_off..field_off + 8].copy_from_slice(&bomb.to_le_bytes());
                }
                _ => {
                    let extra = 1 + rng.gen_range(64);
                    let base = buf.len();
                    buf.resize(base + extra, 0);
                    rng.fill_bytes(&mut buf[base..]);
                }
            }
        }
        fs::write(&path, &buf).unwrap();
        let _ = parse_shard_header(&path);
        if i % 4 == 0 {
            let _ = inspect_model(&path);
        } else if i % 4 == 1 {
            let _ = inspect_draft_gguf_verified(&path);
        }

        let direct = sha256_bytes(&buf);
        if i % 15 == 0 {
            let mut cursor = Cursor::new(buf.as_slice());
            let (sz, streamed) = compute_reader_size_and_sha256(&mut cursor)
                .expect("in-memory Cursor SHA-256 must not fail");
            assert_eq!(sz, buf.len() as u64);
            assert_eq!(streamed, direct);
        }
    }
}

#[test]
fn fuzz_smoke_gguf_geometry_and_validators() {
    let td = TempDirGuard::new("geom");
    let path = td.path().join("seed.gguf");
    fs::write(&path, build_valid_trunk_seed()).unwrap();
    let parsed_trunk = parse_shard_header(&path).unwrap();

    let mut rng = SplitMix64::new(0x660F_F055_0002_0002);
    let edge_dims = [0u64, 1, 16, 31, 32, 255, 256, 1 << 30, 1 << 62, u64::MAX];

    for i in 0..5_000 {
        let ggml_ty = if i % 4 == 0 {
            rng.next_u64() as u32
        } else {
            (i % 48) as u32
        };
        let _ = ggml_type_layout(ggml_ty);

        let ndims = i % 6;
        let mut dims = Vec::with_capacity(ndims);
        for _ in 0..ndims {
            let d = if rng.gen_range(2) == 0 {
                edge_dims[rng.gen_range(edge_dims.len())]
            } else {
                rng.next_u64()
            };
            dims.push(d);
        }
        let _ = tensor_byte_size(&dims, ggml_ty);

        let align_cand = match i % 5 {
            0 => 0,
            1 => MAX_ALIGNMENT.saturating_mul(2),
            2 => u64::MAX,
            3 => 1u64.wrapping_shl((i % 64) as u32),
            _ => rng.next_u64(),
        };
        let _ = validate_alignment(align_cand);
        let _ = align_up(rng.next_u64(), align_cand);

        let slen = rng.gen_range(96);
        let mut raw = vec![0u8; slen];
        rng.fill_bytes(&mut raw);
        let s = String::from_utf8_lossy(&raw);
        let _ = validate_gguf_key(&s);
        let _ = validate_tensor_name(&s);
        let _ = parse_block_index_checked(&s);
        let _ = parse_block_index(&s);
        let _ = classify_shard_tensor(std::slice::from_ref(&parsed_trunk), &s);
    }

    // Explicit overflow checks must strictly return Err.
    assert!(tensor_byte_size(&[u64::MAX, 2], 0).is_err());
    assert!(tensor_byte_size(&[1 << 62, 1 << 4], 0).is_err());
    assert!(validate_alignment(0).is_err());
    assert!(validate_alignment(33).is_err());
    assert!(validate_alignment(MAX_ALIGNMENT * 2).is_err());
    assert!(align_up(u64::MAX, 32).is_err());
}
