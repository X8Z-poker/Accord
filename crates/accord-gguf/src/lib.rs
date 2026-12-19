//! Generic GGUF v2/v3 metadata inspector and constant-memory stage slicer for Accord.

mod fs_os;
pub mod draft;
pub mod fs_safety;
pub mod geometry;
pub mod header;
pub mod model;
mod reader;
pub mod sha256;
pub mod slice_size;
pub mod slicer;
mod split_name;

pub use draft::{
    DEFAULT_MTP_VERIFY_WINDOW, DraftModelSummary, inspect_draft_gguf_header,
    inspect_draft_gguf_verified,
};
pub use fs_safety::{FileIdentity, file_identity, file_identity_handle, paths_alias};
pub use header::{
    DEFAULT_ALIGNMENT, GGUF_MAGIC, MAX_ALIGNMENT, MAX_HEADER_BYTES, MAX_KEY_BYTES,
    MAX_TENSOR_NAME_BYTES, MetadataValue, ParsedShard, TensorEntry, align_up, ggml_type_layout,
    parse_shard_header, tensor_byte_size, validate_alignment, validate_gguf_key,
    validate_tensor_name,
};
pub use model::{
    LayerFootprint, MAX_PHYSICAL_LAYERS, MAX_SHARDS, ModelSummary, TensorPlacement,
    classify_shard_tensor, discover_shards, inspect_model, inspect_model_verified,
    is_routed_expert_tensor, parse_block_index, parse_block_index_checked, resolve_shard_n_layers,
};
pub use sha256::{
    Sha256Hasher, compute_file_sha256, compute_reader_size_and_sha256, sha256_bytes,
};
pub use slice_size::SliceSizeIndex;
pub use slicer::{
    SliceOptions, SliceRole, SliceStats, estimate_exact_slice_gguf_bytes,
    estimate_stage_gguf_overhead_bytes, slice_stage_gguf, slice_stage_gguf_with_opts,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs_safety::PublishTestHooks;
    use crate::header::parse_shard_header_with_budget_stats;
    use crate::model::{inspect_model_verified_with_hook, inspect_model_with_budget};
    use crate::slicer::{slice_stage_gguf_with_budget, slice_stage_gguf_with_hooks};
    use std::cell::RefCell;
    use std::fs::{self, File};
    use std::io::{self, Read};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempDirGuard(PathBuf);
    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "accord_gguf_test_{label}_{}_{seq}",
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

    #[derive(Clone)]
    struct RawTensorSpec {
        name: Vec<u8>,
        dims: Vec<u64>,
        ggml_type: u32,
        offset_override: Option<u64>,
        payload: Vec<u8>,
    }

    impl RawTensorSpec {
        fn f32_vec(name: impl Into<String>, fill: u8) -> Self {
            Self {
                name: name.into().into_bytes(),
                dims: vec![32],
                ggml_type: 0,
                offset_override: None,
                payload: vec![fill; 128],
            }
        }
    }

    enum RawKvVal {
        U16(u16),
        U32(u32),
        I32(i32),
        F32Bits(u32),
        Bool(bool),
        Str(String),
        RawStrBytes(Vec<u8>),
        StrArray(Vec<Vec<u8>>),
    }

    fn write_gguf_string(out: &mut Vec<u8>, bytes: &[u8]) {
        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(bytes);
    }

    fn build_gguf_bytes(
        alignment: u64,
        kvs: &[(&[u8], RawKvVal)],
        tensors: &[RawTensorSpec],
        pad_final_tensor: bool,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

        for (k, v) in kvs {
            write_gguf_string(&mut out, k);
            match v {
                RawKvVal::U16(n) => {
                    out.extend_from_slice(&2u32.to_le_bytes());
                    out.extend_from_slice(&n.to_le_bytes());
                }
                RawKvVal::U32(n) => {
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&n.to_le_bytes());
                }
                RawKvVal::I32(n) => {
                    out.extend_from_slice(&5u32.to_le_bytes());
                    out.extend_from_slice(&n.to_le_bytes());
                }
                RawKvVal::F32Bits(bits) => {
                    out.extend_from_slice(&6u32.to_le_bytes());
                    out.extend_from_slice(&bits.to_le_bytes());
                }
                RawKvVal::Bool(b) => {
                    out.extend_from_slice(&7u32.to_le_bytes());
                    out.push(u8::from(*b));
                }
                RawKvVal::Str(s) => {
                    out.extend_from_slice(&8u32.to_le_bytes());
                    write_gguf_string(&mut out, s.as_bytes());
                }
                RawKvVal::RawStrBytes(b) => {
                    out.extend_from_slice(&8u32.to_le_bytes());
                    write_gguf_string(&mut out, b);
                }
                RawKvVal::StrArray(items) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&8u32.to_le_bytes());
                    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for it in items {
                        write_gguf_string(&mut out, it);
                    }
                }
            }
        }

        let mut planned = Vec::with_capacity(tensors.len());
        let mut cur = 0u64;
        for t in tensors {
            let off = t.offset_override.unwrap_or(cur);
            planned.push(off);
            let padded = align_up(t.payload.len() as u64, alignment).unwrap();
            cur = off + padded;
        }

        for (t, &off) in tensors.iter().zip(&planned) {
            write_gguf_string(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ggml_type.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
        }

        let data_base = align_up(out.len() as u64, alignment).unwrap() as usize;
        out.resize(data_base, 0);

        for (idx, (t, &off)) in tensors.iter().zip(&planned).enumerate() {
            let start = data_base + off as usize;
            if out.len() < start {
                out.resize(start, 0);
            }
            let end = start + t.payload.len();
            if out.len() < end {
                out.resize(end, 0);
            }
            out[start..end].copy_from_slice(&t.payload);
            if pad_final_tensor || idx + 1 < tensors.len() {
                let padded_end = data_base
                    + (off + align_up(t.payload.len() as u64, alignment).unwrap()) as usize;
                if out.len() < padded_end {
                    out.resize(padded_end, 0);
                }
            }
        }
        out
    }

    fn write_tiny_gguf(path: &Path, n_layers: usize) {
        let kvs = vec![
            (b"general.architecture".as_slice(), RawKvVal::Str("qwen3moe".into())),
            (b"qwen3moe.block_count".as_slice(), RawKvVal::U32(n_layers as u32)),
            (b"qwen3moe.embedding_length".as_slice(), RawKvVal::U32(2048)),
        ];
        let mut tensors = vec![
            RawTensorSpec::f32_vec("token_embd.weight", 1),
            RawTensorSpec::f32_vec("output_norm.weight", 2),
        ];
        let mut fill = 3u8;
        for l in 0..n_layers {
            tensors.push(RawTensorSpec::f32_vec(format!("blk.{l}.attn_q.weight"), fill));
            fill = fill.wrapping_add(1);
            tensors.push(RawTensorSpec::f32_vec(
                format!("blk.{l}.ffn_gate_exps.weight"),
                fill,
            ));
            fill = fill.wrapping_add(1);
        }
        let bytes = build_gguf_bytes(32, &kvs, &tensors, true);
        fs::write(path, bytes).unwrap();
    }

    fn to_hex(digest: &[u8; 32]) -> String {
        digest.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        assert_eq!(
            to_hex(&sha256_bytes(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            to_hex(&sha256_bytes(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            to_hex(&sha256_bytes(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn model_summary_defaults_serde_and_explicit_zero_hc_n_rejection() {
        let def = ModelSummary::default();
        assert_eq!(def.hc_n, 1);
        assert_eq!(def.loop_visits, 1);
        assert_eq!(def.max_ple_layer, None);

        let minimal_json = r#"{
            "arch": "qwen3moe",
            "n_layers": 0,
            "head_and_embed_bytes": 0,
            "dictionary_table_bytes": 0,
            "layers": [],
            "shard_paths": []
        }"#;
        let de: ModelSummary = serde_json::from_str(minimal_json).unwrap();
        assert_eq!(de.hc_n, 1);
        assert_eq!(de.loop_visits, 1);
        assert_eq!(de.max_ple_layer, None);

        let dir = TempDirGuard::new("zero_hcn");
        let bad = dir.path().join("zero_hcn.gguf");
        let kvs = vec![
            (b"general.architecture".as_slice(), RawKvVal::Str("qwen4exp".into())),
            (b"qwen4exp.block_count".as_slice(), RawKvVal::U32(2)),
            (b"qwen4exp.hyper_connection.count".as_slice(), RawKvVal::U32(0)),
        ];
        let tensors = vec![
            RawTensorSpec::f32_vec("token_embd.weight", 1),
            RawTensorSpec::f32_vec("output_norm.weight", 2),
            RawTensorSpec::f32_vec("blk.0.attn_q.weight", 3),
            RawTensorSpec::f32_vec("blk.0.ffn_gate.weight", 4),
            RawTensorSpec::f32_vec("blk.1.attn_q.weight", 5),
            RawTensorSpec::f32_vec("blk.1.ffn_gate.weight", 6),
        ];
        fs::write(&bad, build_gguf_bytes(32, &kvs, &tensors, true)).unwrap();

        let err = inspect_model(&bad).unwrap_err();
        assert!(err.to_string().contains("must be >= 1"), "unexpected err: {err}");
        let raw_shard = parse_shard_header(&bad).unwrap();
        let out = dir.path().join("out.gguf");
        let slice_err = slice_stage_gguf(&[raw_shard], 1, 2, SliceRole::Stage, &out).unwrap_err();
        assert!(
            slice_err.to_string().contains("must be >= 1"),
            "unexpected slicer err: {slice_err}"
        );
    }

    #[test]
    fn inspects_and_slices_stage_cleanly() {
        let dir = TempDirGuard::new("smoke");
        let src = dir.path().join("tiny.gguf");
        let head = dir.path().join("head.gguf");
        let tail = dir.path().join("tail.gguf");
        write_tiny_gguf(&src, 4);

        let (sum, shards) = inspect_model_verified(&src).unwrap();
        assert!(sum.is_complete_model());
        assert_eq!(sum.arch, "qwen3moe");
        assert_eq!(sum.n_layers, 4);
        assert_eq!(sum.hidden_dim, 2048);
        assert_eq!(sum.hc_n, 1);
        assert_eq!(sum.loop_range, None);
        assert_eq!(sum.loop_visits, 1);
        assert_eq!(sum.head_and_embed_bytes, 256);
        assert_eq!(sum.layers[2].dense_bytes, 128);
        assert_eq!(sum.layers[2].routed_expert_bytes, 128);
        assert_eq!(sum.shard_digests.len(), 1);
        assert_eq!(sum.shard_digests[0], compute_file_sha256(&src).unwrap());

        assert!(
            slice_stage_gguf(&shards, 0, 2, SliceRole::Stage, &tail)
                .unwrap_err()
                .to_string()
                .contains("first_layer > 0")
        );

        let est_head = estimate_exact_slice_gguf_bytes(&shards, 0, 2, SliceRole::Head, 4).unwrap();
        let head_stats = slice_stage_gguf(&shards, 0, 2, SliceRole::Head, &head).unwrap();
        assert_eq!(head_stats.tensors_written, 6);
        assert_eq!(head_stats.bytes_written, est_head);
        let (head_sum, _) = inspect_model(&head).unwrap();
        assert!(!head_sum.is_complete_model());

        let est_tail = estimate_exact_slice_gguf_bytes(&shards, 2, 4, SliceRole::Stage, 4).unwrap();
        let stats = slice_stage_gguf(&shards, 2, 4, SliceRole::Stage, &tail).unwrap();
        assert_eq!(stats.tensors_written, 4);
        assert_eq!(stats.bytes_written, est_tail);
        assert_eq!(stats.bytes_written, stats.total_bytes_written);
        assert_eq!(stats.output_sha256, compute_file_sha256(&tail).unwrap());

        let (tail_sum, tail_shards) = inspect_model(&tail).unwrap();
        assert!(!tail_sum.is_complete_model());
        assert_eq!(tail_shards[0].tensors.len(), 4);
        assert_eq!(tail_shards[0].tensors[0].name, "blk.2.attn_q.weight");
    }

    #[test]
    fn inspect_model_verified_hashes_same_open_handle_across_atomic_replace() {
        let dir = TempDirGuard::new("verified_handle");
        let src = dir.path().join("model.gguf");
        let replacement = dir.path().join("replacement.gguf");
        write_tiny_gguf(&src, 2);
        write_tiny_gguf(&replacement, 4);
        let orig_hash = compute_file_sha256(&src).unwrap();
        let repl_hash = compute_file_sha256(&replacement).unwrap();
        assert_ne!(orig_hash, repl_hash);

        let repl_clone = replacement.clone();
        let (sum, _) = inspect_model_verified_with_hook(&src, &|p| {
            fs::rename(&repl_clone, p).expect("atomic rename of open shard failed");
        })
        .unwrap();

        assert_eq!(compute_file_sha256(&src).unwrap(), repl_hash);
        assert_eq!(sum.n_layers, 2);
        assert_eq!(sum.shard_digests, vec![orig_hash]);
    }

    #[test]
    fn rejects_alias_and_same_file_output_preserving_source_hash() {
        let dir = TempDirGuard::new("alias");
        let src = dir.path().join("tiny.gguf");
        write_tiny_gguf(&src, 2);
        let orig_hash = compute_file_sha256(&src).unwrap();
        let (_, shards) = inspect_model(&src).unwrap();

        let err = slice_stage_gguf_with_opts(
            &shards,
            0,
            2,
            SliceRole::Head,
            &src,
            SliceOptions {
                overwrite: true,
                verify_output_sha256: true,
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("aliases"), "unexpected err: {err}");
        assert_eq!(compute_file_sha256(&src).unwrap(), orig_hash);

        let sub = dir.path().join("sub");
        fs::create_dir_all(&sub).unwrap();
        let dotdot = sub.join("..").join("tiny.gguf");
        assert!(paths_alias(&src, &dotdot).unwrap());
        assert!(slice_stage_gguf_with_opts(
            &shards,
            0,
            2,
            SliceRole::Head,
            &dotdot,
            SliceOptions {
                overwrite: true,
                verify_output_sha256: true,
            },
        )
        .is_err());
        assert_eq!(compute_file_sha256(&src).unwrap(), orig_hash);

        assert!(slice_stage_gguf_with_opts(
            &shards,
            0,
            2,
            SliceRole::Head,
            dir.path(),
            SliceOptions {
                overwrite: true,
                verify_output_sha256: true,
            },
        )
        .is_err());

        let hl = dir.path().join("hardlink_alias.gguf");
        if fs::hard_link(&src, &hl).is_ok() {
            assert!(paths_alias(&src, &hl).unwrap());
            assert!(slice_stage_gguf_with_opts(
                &shards,
                0,
                2,
                SliceRole::Head,
                &hl,
                SliceOptions {
                    overwrite: true,
                    verify_output_sha256: true,
                },
            )
            .is_err());
            assert_eq!(compute_file_sha256(&src).unwrap(), orig_hash);
        }

        for entry in fs::read_dir(dir.path()).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(!name.contains(".part."), "leftover temp file {name}");
        }
    }

    #[test]
    fn no_clobber_pub_time_collision_and_platform_operation_faults() {
        let dir = TempDirGuard::new("noclobber");
        let src = dir.path().join("tiny.gguf");
        let out = dir.path().join("stage.gguf");
        write_tiny_gguf(&src, 4);
        let src_hash = compute_file_sha256(&src).unwrap();
        let (_, shards) = inspect_model(&src).unwrap();

        // 1. Pre-existing sentinel rejected without overwrite
        fs::write(&out, b"SENTINEL_PRECHECK").unwrap();
        let sentinel_id = file_identity(&out).unwrap();
        let sentinel_hash = compute_file_sha256(&out).unwrap();
        let err = slice_stage_gguf(&shards, 1, 3, SliceRole::Stage, &out).unwrap_err();
        assert!(err.to_string().contains("overwrite"), "unexpected err: {err}");
        assert_eq!(file_identity(&out).unwrap(), sentinel_id);
        assert_eq!(compute_file_sha256(&out).unwrap(), sentinel_hash);
        fs::remove_file(&out).unwrap();

        // 2. Publication-time collision (winner created AFTER `.part` is written, synced, verified!)
        let winner_bytes = b"CONCURRENT_WINNER_PAYLOAD";
        let winner_id_cell: RefCell<Option<FileIdentity>> = RefCell::new(None);
        let race_hooks = PublishTestHooks {
            before_publish: Some(&|_part, dst| {
                fs::write(dst, winner_bytes).unwrap();
                *winner_id_cell.borrow_mut() = Some(file_identity(dst).unwrap());
            }),
            ..Default::default()
        };
        let err = slice_stage_gguf_with_hooks(
            &shards,
            1,
            3,
            SliceRole::Stage,
            &out,
            SliceOptions {
                overwrite: false,
                verify_output_sha256: true,
            },
            &race_hooks,
        )
        .unwrap_err();
        assert!(err.to_string().contains("overwrite"), "unexpected err: {err}");
        assert_eq!(fs::read(&out).unwrap(), winner_bytes);
        assert_eq!(file_identity(&out).unwrap(), winner_id_cell.into_inner().unwrap());
        assert_eq!(compute_file_sha256(&src).unwrap(), src_hash);
        for entry in fs::read_dir(dir.path()).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(!name.contains(".part."), "leftover temp file {name}");
        }

        // 3. Post-part swap tampering: pinned identity catches swap AND replacement SURVIVES with same OS ID!
        let tamper_out = dir.path().join("tamper.gguf");
        let observed_part: RefCell<Option<(PathBuf, FileIdentity)>> = RefCell::new(None);
        let tamper_payload = b"REPLACEMENT_MUST_SURVIVE";
        let tamper_hooks = PublishTestHooks {
            before_publish: Some(&|part, _dst| {
                let fake = part.with_extension("fake");
                fs::write(&fake, tamper_payload).unwrap();
                fs::rename(&fake, part).expect("swap .part pathname");
                let fake_id = file_identity(part).unwrap();
                *observed_part.borrow_mut() = Some((part.to_path_buf(), fake_id));
            }),
            ..Default::default()
        };
        let err = slice_stage_gguf_with_hooks(
            &shards,
            1,
            3,
            SliceRole::Stage,
            &tamper_out,
            SliceOptions::default(),
            &tamper_hooks,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("changed identity"),
            "expected identity tamper error, got: {err}"
        );
        assert!(!tamper_out.exists());
        let (swapped_part, expected_repl_id) = observed_part.into_inner().unwrap();
        assert_eq!(file_identity(&swapped_part).unwrap(), expected_repl_id);
        assert_eq!(fs::read(&swapped_part).unwrap(), tamper_payload);
        fs::remove_file(&swapped_part).unwrap();
        #[cfg(unix)]
        if let Some(stage_dir) = swapped_part.parent() {
            if stage_dir != dir.path() {
                fs::remove_dir(stage_dir).unwrap();
            }
        }

        // 4. Platform-native operation-boundary fault injection:
        #[cfg(windows)]
        {
            // (a) Handle-rename unsupported/failure propagates directly (no pathname fallback!) and cleans up `.part` via handle disposition
            let rename_fail_out = dir.path().join("win_rename_fail.gguf");
            let rename_hooks = PublishTestHooks {
                inject_handle_rename_error: Some(&|| {
                    io::Error::new(io::ErrorKind::Unsupported, "injected unsupported handle rename")
                }),
                ..Default::default()
            };
            let err = slice_stage_gguf_with_hooks(
                &shards,
                1,
                3,
                SliceRole::Stage,
                &rename_fail_out,
                SliceOptions::default(),
                &rename_hooks,
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("failed to publish"),
                "unexpected err: {err}"
            );
            assert!(!rename_fail_out.exists());
            for entry in fs::read_dir(dir.path()).unwrap() {
                let name = entry.unwrap().file_name().to_string_lossy().into_owned();
                assert!(!name.contains(".part."), "leftover temp file {name}");
            }

            // (b) Handle-disposition error on failed rename preserves destination winner & reports disposition failure
            let disp_hooks = PublishTestHooks {
                inject_handle_rename_error: Some(&|| {
                    io::Error::new(io::ErrorKind::AlreadyExists, "injected collision")
                }),
                inject_disposition_error: Some(&|| {
                    io::Error::other("injected handle disposition failure")
                }),
                ..Default::default()
            };
            let disp_out = dir.path().join("win_disp_fail.gguf");
            let err = slice_stage_gguf_with_hooks(
                &shards,
                1,
                3,
                SliceRole::Stage,
                &disp_out,
                SliceOptions::default(),
                &disp_hooks,
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("disposition cleanup failed"),
                "unexpected err: {err}"
            );
            assert!(!disp_out.exists());
            // Clean up any temp part left intentionally by injected disposition failure.
            for entry in fs::read_dir(dir.path()).unwrap() {
                let p = entry.unwrap().path();
                if p.file_name().unwrap().to_string_lossy().contains(".part.") {
                    let _ = fs::remove_file(p);
                }
            }
        }

        #[cfg(unix)]
        {
            let fsync_out = dir.path().join("unix_fsync_fail.gguf");
            let fsync_hooks = PublishTestHooks {
                inject_parent_fsync_error: Some(&|| io::Error::other("injected EIO on dir fsync")),
                ..Default::default()
            };
            let err = slice_stage_gguf_with_hooks(
                &shards,
                1,
                3,
                SliceRole::Stage,
                &fsync_out,
                SliceOptions::default(),
                &fsync_hooks,
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("published output")
                    && err.to_string().contains("post-publish durability failed")
            );
            assert!(fsync_out.is_file());

            let unlink_out = dir.path().join("unix_unlink_fail.gguf");
            let unlink_hooks = PublishTestHooks {
                inject_unlink_error: Some(&|| io::Error::other("injected EBUSY on unlinkat")),
                ..Default::default()
            };
            let err = slice_stage_gguf_with_hooks(
                &shards,
                1,
                3,
                SliceRole::Stage,
                &unlink_out,
                SliceOptions::default(),
                &unlink_hooks,
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("published output")
                    && err.to_string().contains("post-publish cleanup failed")
            );
            assert!(unlink_out.is_file());
        }

        // 5. Explicit overwrite=true cleanly replaces existing sentinel via handle-relative rename
        let stats = slice_stage_gguf_with_opts(
            &shards,
            1,
            3,
            SliceRole::Stage,
            &out,
            SliceOptions {
                overwrite: true,
                verify_output_sha256: true,
            },
        )
        .unwrap();
        assert_eq!(stats.output_sha256, compute_file_sha256(&out).unwrap());
        assert_ne!(fs::read(&out).unwrap(), winner_bytes);
        for entry in fs::read_dir(dir.path()).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(!name.contains(".part."), "leftover temp file {name}");
        }
    }

    /// Independent strict `ggml`-style GGUF v3 reader implementing `gguf_init_from_file_impl`.
    fn strict_ggml_verify_file(path: &Path) -> (u64, u64, Vec<(String, u64, u64, Vec<u8>, Vec<u8>)>) {
        let mut raw = Vec::new();
        File::open(path).unwrap().read_to_end(&mut raw).unwrap();

        let read_u32 = |pos: &mut usize| -> u32 {
            let v = u32::from_le_bytes(raw[*pos..*pos + 4].try_into().unwrap());
            *pos += 4;
            v
        };
        let read_u64 = |pos: &mut usize| -> u64 {
            let v = u64::from_le_bytes(raw[*pos..*pos + 8].try_into().unwrap());
            *pos += 8;
            v
        };
        let read_str = |pos: &mut usize| -> String {
            let n = read_u64(pos) as usize;
            let s = std::str::from_utf8(&raw[*pos..*pos + n]).unwrap().to_string();
            *pos += n;
            s
        };

        assert_eq!(&raw[0..4], b"GGUF");
        let mut pos = 4usize;
        assert_eq!(read_u32(&mut pos), 3);
        let n_tensors = read_u64(&mut pos) as usize;
        let n_kv = read_u64(&mut pos) as usize;

        let mut alignment = 32u64;
        for _ in 0..n_kv {
            let k = read_str(&mut pos);
            let vt = read_u32(&mut pos);
            match vt {
                0 | 1 | 7 => pos += 1,
                2 | 3 => pos += 2,
                4 => {
                    let v = read_u32(&mut pos);
                    if k == "general.alignment" {
                        alignment = v as u64;
                    }
                }
                5 | 6 => pos += 4,
                8 => {
                    let _ = read_str(&mut pos);
                }
                10 | 11 | 12 => pos += 8,
                9 => {
                    let et = read_u32(&mut pos);
                    let len = read_u64(&mut pos) as usize;
                    match et {
                        0 | 1 | 7 => pos += len,
                        2 | 3 => pos += len * 2,
                        4 | 5 | 6 => pos += len * 4,
                        10 | 11 | 12 => pos += len * 8,
                        8 => {
                            for _ in 0..len {
                                let _ = read_str(&mut pos);
                            }
                        }
                        _ => panic!("unexpected array elem type {et}"),
                    }
                }
                _ => panic!("unexpected kv type {vt}"),
            }
        }
        assert!(alignment.is_power_of_two() && alignment <= MAX_ALIGNMENT);

        let ggml_pad = |x: u64, n: u64| -> u64 { (x + n - 1) & !(n - 1) };
        let mut running_size = 0u64;
        let mut infos = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = read_str(&mut pos);
            let ndim = read_u32(&mut pos) as usize;
            let mut dims = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                dims.push(read_u64(&mut pos));
            }
            let ggml_type = read_u32(&mut pos);
            let offset = read_u64(&mut pos);
            assert_eq!(
                offset, running_size,
                "tensor {name} offset {offset} != cumulative padded size {running_size}"
            );
            let nbytes = match ggml_type {
                0 => dims.iter().product::<u64>() * 4,
                8 => {
                    assert_eq!(dims[0] % 32, 0);
                    (dims[0] / 32) * 34 * dims[1..].iter().product::<u64>()
                }
                other => panic!("unexpected test type {other}"),
            };
            let padded = ggml_pad(nbytes, alignment);
            running_size += padded;
            infos.push((name, offset, nbytes, padded - nbytes));
        }

        let data_base = ggml_pad(pos as u64, alignment);
        assert_eq!(
            raw.len() as u64,
            data_base + running_size,
            "file length must include exact trailing alignment padding after final tensor"
        );

        let mut out = Vec::with_capacity(infos.len());
        for (name, offset, nbytes, pad_len) in infos {
            let start = (data_base + offset) as usize;
            let payload = raw[start..start + nbytes as usize].to_vec();
            let trailing_pad =
                raw[start + nbytes as usize..start + (nbytes + pad_len) as usize].to_vec();
            out.push((name, offset, nbytes, payload, trailing_pad));
        }
        (alignment, data_base, out)
    }

    #[test]
    fn unaligned_34b_q8_0_final_tensor_has_exact_payload_and_30b_zero_padding() {
        let dir = TempDirGuard::new("q8_0_pad");
        let src = dir.path().join("q8_0_src.gguf");
        let stage = dir.path().join("q8_0_stage.gguf");

        let q8_payload: Vec<u8> = (0u8..34u8).map(|i| 0xA0u8.wrapping_add(i)).collect();
        let attn_payload = vec![0x5Au8; 128];
        let kvs = vec![
            (b"general.architecture".as_slice(), RawKvVal::Str("qwen3moe".into())),
            (b"qwen3moe.block_count".as_slice(), RawKvVal::U32(2)),
        ];
        let tensors = vec![
            RawTensorSpec::f32_vec("token_embd.weight", 0x11),
            RawTensorSpec::f32_vec("output_norm.weight", 0x12),
            RawTensorSpec::f32_vec("blk.0.attn_q.weight", 0x22),
            RawTensorSpec::f32_vec("blk.0.ffn_gate.weight", 0x23),
            RawTensorSpec {
                name: b"blk.1.attn_q.weight".to_vec(),
                dims: vec![32],
                ggml_type: 0,
                offset_override: None,
                payload: attn_payload.clone(),
            },
            RawTensorSpec {
                name: b"blk.1.ffn_gate.weight".to_vec(),
                dims: vec![32],
                ggml_type: 8,
                offset_override: None,
                payload: q8_payload.clone(),
            },
        ];
        fs::write(&src, build_gguf_bytes(32, &kvs, &tensors, true)).unwrap();

        let (_, shards) = inspect_model(&src).unwrap();
        let stats = slice_stage_gguf(&shards, 1, 2, SliceRole::Stage, &stage).unwrap();
        assert_eq!(stats.tensors_written, 2);

        let (align, _data_base, verified) = strict_ggml_verify_file(&stage);
        assert_eq!(align, 32);
        assert_eq!(verified.len(), 2);
        assert_eq!(verified[0].0, "blk.1.attn_q.weight");
        assert_eq!(verified[0].1, 0);
        assert_eq!(verified[0].2, 128);
        assert_eq!(verified[0].3, attn_payload);
        assert!(verified[0].4.is_empty());

        assert_eq!(verified[1].0, "blk.1.ffn_gate.weight");
        assert_eq!(verified[1].1, 128);
        assert_eq!(verified[1].2, 34);
        assert_eq!(verified[1].3, q8_payload);
        assert_eq!(verified[1].4.len(), 30);
        assert!(verified[1].4.iter().all(|&b| b == 0));
    }

    #[test]
    fn split_shards_discovery_width_overflow_totals_and_multi_shard_budget() {
        let dir = TempDirGuard::new("split");
        let s1 = dir.path().join("demo-00001-of-00002.gguf");
        let s2 = dir.path().join("demo-00002-of-00002.gguf");

        let pad_val = "x".repeat(16_384);
        let kvs1 = vec![
            (b"general.architecture".as_slice(), RawKvVal::Str("qwen3moe".into())),
            (b"qwen3moe.block_count".as_slice(), RawKvVal::U32(2)),
            (b"general.description".as_slice(), RawKvVal::Str(pad_val.clone())),
            (b"split.no".as_slice(), RawKvVal::U16(0)),
            (b"split.count".as_slice(), RawKvVal::U16(2)),
            (b"split.tensors.count".as_slice(), RawKvVal::I32(6)),
        ];
        let kvs2 = vec![
            (b"general.description".as_slice(), RawKvVal::Str(pad_val)),
            (b"split.no".as_slice(), RawKvVal::U16(1)),
            (b"split.count".as_slice(), RawKvVal::U16(2)),
            (b"split.tensors.count".as_slice(), RawKvVal::I32(6)),
        ];
        let t1 = vec![
            RawTensorSpec::f32_vec("token_embd.weight", 1),
            RawTensorSpec::f32_vec("output_norm.weight", 2),
            RawTensorSpec::f32_vec("blk.0.attn_q.weight", 3),
            RawTensorSpec::f32_vec("blk.0.ffn_gate.weight", 4),
        ];
        let t2 = vec![
            RawTensorSpec::f32_vec("blk.1.attn_q.weight", 5),
            RawTensorSpec::f32_vec("blk.1.ffn_gate.weight", 6),
        ];
        fs::write(&s1, build_gguf_bytes(32, &kvs1, &t1, true)).unwrap();
        fs::write(&s2, build_gguf_bytes(32, &kvs2, &t2, true)).unwrap();

        let (sum, shards) = inspect_model(&s1).unwrap();
        assert_eq!(sum.n_layers, 2);
        assert_eq!(shards.len(), 2);

        // Multi-shard budget oracle: use the EXACT SAME `tight_limit` for shard 1 PASS,
        // shard 2 PASS, and combined `inspect_model_with_budget` FAIL on shard 2!
        let (_, r1, p1) =
            parse_shard_header_with_budget_stats(&mut File::open(&s1).unwrap(), &s1, MAX_HEADER_BYTES)
                .unwrap();
        let (_, r2, p2) =
            parse_shard_header_with_budget_stats(&mut File::open(&s2).unwrap(), &s2, MAX_HEADER_BYTES)
                .unwrap();
        let tight_limit = p1.max(p2) + 512;
        assert!(tight_limit < r1 + r2);
        assert!(
            parse_shard_header_with_budget_stats(&mut File::open(&s1).unwrap(), &s1, tight_limit)
                .is_ok(),
            "shard 1 must fit individually at tight_limit={tight_limit}"
        );
        assert!(
            parse_shard_header_with_budget_stats(&mut File::open(&s2).unwrap(), &s2, tight_limit)
                .is_ok(),
            "shard 2 must fit individually at tight_limit={tight_limit}"
        );
        let multi_err = inspect_model_with_budget(&s1, tight_limit).unwrap_err();
        assert!(
            multi_err.to_string().contains("budget exceeded"),
            "expected multi-shard budget error at tight_limit={tight_limit}, got: {multi_err}"
        );

        // Inconsistent digit width & numeric overflow in split filename
        let bad_w = dir.path().join("demo-1-of-02.gguf");
        fs::write(&bad_w, b"GGUF").unwrap();
        assert!(discover_shards(&bad_w).unwrap_err().to_string().contains("digit width"));
        fs::remove_file(&bad_w).unwrap();

        let ovf = dir.path().join("demo-99999999999999999999999999-of-99999999999999999999999999.gguf");
        fs::write(&ovf, b"GGUF").unwrap();
        assert!(discover_shards(&ovf).unwrap_err().to_string().contains("overflow"));
        fs::remove_file(&ovf).unwrap();

        // Missing / negative / contradictory / equal-wrong split.tensors.count
        let missing_stc_kvs2 = vec![
            (b"split.no".as_slice(), RawKvVal::U16(1)),
            (b"split.count".as_slice(), RawKvVal::U16(2)),
        ];
        fs::write(&s2, build_gguf_bytes(32, &missing_stc_kvs2, &t2, true)).unwrap();
        assert!(inspect_model(&s1).unwrap_err().to_string().contains("split.tensors.count"));

        let neg_stc_kvs2 = vec![
            (b"split.no".as_slice(), RawKvVal::U16(1)),
            (b"split.count".as_slice(), RawKvVal::U16(2)),
            (b"split.tensors.count".as_slice(), RawKvVal::I32(-6)),
        ];
        fs::write(&s2, build_gguf_bytes(32, &neg_stc_kvs2, &t2, true)).unwrap();
        assert!(inspect_model(&s1).unwrap_err().to_string().contains("split.tensors.count"));

        let mismatch_stc_kvs2 = vec![
            (b"split.no".as_slice(), RawKvVal::U16(1)),
            (b"split.count".as_slice(), RawKvVal::U16(2)),
            (b"split.tensors.count".as_slice(), RawKvVal::I32(7)),
        ];
        fs::write(&s2, build_gguf_bytes(32, &mismatch_stc_kvs2, &t2, true)).unwrap();
        assert!(inspect_model(&s1).unwrap_err().to_string().contains("disagrees"));

        let agree_wrong_1 = vec![
            (b"general.architecture".as_slice(), RawKvVal::Str("qwen3moe".into())),
            (b"qwen3moe.block_count".as_slice(), RawKvVal::U32(2)),
            (b"split.no".as_slice(), RawKvVal::U16(0)),
            (b"split.count".as_slice(), RawKvVal::U16(2)),
            (b"split.tensors.count".as_slice(), RawKvVal::I32(7)),
        ];
        let agree_wrong_2 = vec![
            (b"split.no".as_slice(), RawKvVal::U16(1)),
            (b"split.count".as_slice(), RawKvVal::U16(2)),
            (b"split.tensors.count".as_slice(), RawKvVal::I32(7)),
        ];
        fs::write(&s1, build_gguf_bytes(32, &agree_wrong_1, &t1, true)).unwrap();
        fs::write(&s2, build_gguf_bytes(32, &agree_wrong_2, &t2, true)).unwrap();
        assert!(
            inspect_model(&s1)
                .unwrap_err()
                .to_string()
                .contains("split.tensors.count mismatch: metadata declares 7, found 6")
        );

        let dup_t2 = vec![
            RawTensorSpec::f32_vec("blk.1.attn_q.weight", 5),
            RawTensorSpec::f32_vec("blk.1.ffn_gate.weight", 6),
            RawTensorSpec::f32_vec("blk.0.attn_q.weight", 7),
        ];
        fs::write(&s2, build_gguf_bytes(32, &agree_wrong_2, &dup_t2, true)).unwrap();
        assert!(inspect_model(&s1).unwrap_err().to_string().contains("duplicate tensor name"));

        fs::remove_file(&s2).unwrap();
        assert!(discover_shards(&s1).is_err());
        assert!(inspect_model(&s1).is_err());
    }

    #[test]
    fn rejects_leading_gap_interior_gap_reversed_order_and_truncated_tensors() {
        let dir = TempDirGuard::new("continuity");
        let kvs = vec![(b"general.architecture".as_slice(), RawKvVal::Str("qwen3moe".into()))];

        let leading = dir.path().join("leading_gap.gguf");
        let t_lead = vec![RawTensorSpec {
            name: b"a".to_vec(),
            dims: vec![32],
            ggml_type: 0,
            offset_override: Some(32),
            payload: vec![1; 128],
        }];
        fs::write(&leading, build_gguf_bytes(32, &kvs, &t_lead, true)).unwrap();
        assert!(
            parse_shard_header(&leading)
                .unwrap_err()
                .to_string()
                .contains("expected contiguous offset 0")
        );

        let interior = dir.path().join("interior_gap.gguf");
        let t_int = vec![
            RawTensorSpec {
                name: b"a".to_vec(),
                dims: vec![32],
                ggml_type: 0,
                offset_override: Some(0),
                payload: vec![1; 128],
            },
            RawTensorSpec {
                name: b"b".to_vec(),
                dims: vec![32],
                ggml_type: 0,
                offset_override: Some(160),
                payload: vec![2; 128],
            },
        ];
        fs::write(&interior, build_gguf_bytes(32, &kvs, &t_int, true)).unwrap();
        assert!(
            parse_shard_header(&interior)
                .unwrap_err()
                .to_string()
                .contains("expected contiguous offset 128")
        );

        let reversed = dir.path().join("reversed_3.gguf");
        let t_rev = vec![
            RawTensorSpec {
                name: b"a".to_vec(),
                dims: vec![32],
                ggml_type: 0,
                offset_override: Some(0),
                payload: vec![1; 128],
            },
            RawTensorSpec {
                name: b"b".to_vec(),
                dims: vec![32],
                ggml_type: 0,
                offset_override: Some(256),
                payload: vec![2; 128],
            },
            RawTensorSpec {
                name: b"c".to_vec(),
                dims: vec![32],
                ggml_type: 0,
                offset_override: Some(128),
                payload: vec![3; 128],
            },
        ];
        fs::write(&reversed, build_gguf_bytes(32, &kvs, &t_rev, true)).unwrap();
        assert!(
            parse_shard_header(&reversed)
                .unwrap_err()
                .to_string()
                .contains("expected contiguous offset 128")
        );

        let trunc = dir.path().join("trunc.gguf");
        let t_trunc = vec![RawTensorSpec {
            name: b"a".to_vec(),
            dims: vec![32],
            ggml_type: 8,
            offset_override: None,
            payload: vec![2; 34],
        }];
        let mut bytes = build_gguf_bytes(32, &kvs, &t_trunc, false);
        bytes.pop();
        fs::write(&trunc, &bytes).unwrap();
        assert!(
            parse_shard_header(&trunc)
                .unwrap_err()
                .to_string()
                .contains("exceeds file length")
        );

        assert!(tensor_byte_size(&[16, 2], 8).is_err());
        assert!(tensor_byte_size(&[u64::MAX, 2], 0).is_err());
    }

    #[test]
    fn enforces_literal_identifier_boundaries_and_reallocation_peak_budget() {
        let dir = TempDirGuard::new("grammar_budget");
        let valid_t = vec![RawTensorSpec::f32_vec("a", 1)];

        // Assert constants independently and test literal 65_535/65_536 & 63/64 lengths!
        assert_eq!(MAX_KEY_BYTES, 65_535);
        assert_eq!(MAX_TENSOR_NAME_BYTES, 63);

        let key_ok = vec![b'k'; 65_535];
        let key_bad = vec![b'k'; 65_536];
        let p_key_ok = dir.path().join("key_65535.gguf");
        let p_key_bad = dir.path().join("key_65536.gguf");
        fs::write(&p_key_ok, build_gguf_bytes(32, &[(&key_ok, RawKvVal::U32(1))], &valid_t, true))
            .unwrap();
        fs::write(
            &p_key_bad,
            build_gguf_bytes(32, &[(&key_bad, RawKvVal::U32(1))], &valid_t, true),
        )
        .unwrap();
        assert!(parse_shard_header(&p_key_ok).is_ok());
        assert!(parse_shard_header(&p_key_bad).is_err());

        let t63 = vec![RawTensorSpec {
            name: vec![b'x'; 63],
            dims: vec![32],
            ggml_type: 0,
            offset_override: None,
            payload: vec![1; 128],
        }];
        let t64 = vec![RawTensorSpec {
            name: vec![b'x'; 64],
            dims: vec![32],
            ggml_type: 0,
            offset_override: None,
            payload: vec![1; 128],
        }];
        let p_t63 = dir.path().join("tname_63.gguf");
        let p_t64 = dir.path().join("tname_64.gguf");
        fs::write(&p_t63, build_gguf_bytes(32, &[], &t63, true)).unwrap();
        fs::write(&p_t64, build_gguf_bytes(32, &[], &t64, true)).unwrap();
        assert!(parse_shard_header(&p_t63).is_ok());
        assert!(parse_shard_header(&p_t64).is_err());

        for bad_key in [
            b"General.Name".as_slice(),
            b"general..name".as_slice(),
            b"general.na\0me".as_slice(),
        ] {
            let p = dir.path().join("bad_key.gguf");
            fs::write(&p, build_gguf_bytes(32, &[(bad_key, RawKvVal::U32(1))], &valid_t, true))
                .unwrap();
            assert!(parse_shard_header(&p).is_err());
        }
        let nul_name = dir.path().join("nul_tname.gguf");
        fs::write(
            &nul_name,
            build_gguf_bytes(
                32,
                &[],
                &[RawTensorSpec {
                    name: b"blk.0.\0attn".to_vec(),
                    dims: vec![32],
                    ggml_type: 0,
                    offset_override: None,
                    payload: vec![1; 128],
                }],
                true,
            ),
        )
        .unwrap();
        assert!(parse_shard_header(&nul_name).is_err());

        let bad_str = dir.path().join("bad_str_utf8.gguf");
        fs::write(
            &bad_str,
            build_gguf_bytes(
                32,
                &[(b"general.name", RawKvVal::RawStrBytes(vec![0xFF, 0xFE]))],
                &valid_t,
                true,
            ),
        )
        .unwrap();
        assert!(parse_shard_header(&bad_str).is_err());

        let bad_arr = dir.path().join("bad_arr.gguf");
        fs::write(
            &bad_arr,
            build_gguf_bytes(
                32,
                &[(
                    b"tokenizer.ggml.tokens",
                    RawKvVal::StrArray(vec![b"ok".to_vec(), vec![0x80, 0xFF]]),
                )],
                &valid_t,
                true,
            ),
        )
        .unwrap();
        assert!(parse_shard_header(&bad_arr).is_err());

        // 1,200 descriptors: straddle FINAL live size vs REALLOCATION PEAK!
        let desc_file = dir.path().join("budget_1200_desc.gguf");
        let many_t: Vec<RawTensorSpec> = (0..1200)
            .map(|i| RawTensorSpec {
                name: format!("t.{i:04}.w").into_bytes(),
                dims: vec![8],
                ggml_type: 0,
                offset_override: None,
                payload: vec![1; 32],
            })
            .collect();
        fs::write(&desc_file, build_gguf_bytes(32, &[], &many_t, true)).unwrap();

        let (parsed_big, retained_big, peak_big) = parse_shard_header_with_budget_stats(
            &mut File::open(&desc_file).unwrap(),
            &desc_file,
            MAX_HEADER_BYTES,
        )
        .unwrap();
        assert_eq!(parsed_big.tensors.len(), 1200);
        assert!(
            peak_big > retained_big,
            "expected reallocation+transient peak ({peak_big}) > final retained ({retained_big})"
        );
        let independent_retained =
            (parsed_big.tensors.capacity() * std::mem::size_of::<TensorEntry>()) as u64
                + parsed_big
                    .tensors
                    .iter()
                    .map(|t| (t.name.capacity() + t.dims.capacity() * 8 + t.shard_path.as_os_str().len()) as u64)
                    .sum::<u64>();
        assert!(independent_retained <= retained_big);

        // Straddle: strictly above peak PASSES; strictly between retained and peak FAILS!
        assert!(
            parse_shard_header_with_budget_stats(
                &mut File::open(&desc_file).unwrap(),
                &desc_file,
                peak_big,
            )
            .is_ok()
        );
        let straddle_desc = retained_big + (peak_big - retained_big) / 2;
        assert!(straddle_desc > retained_big && straddle_desc < peak_big);
        assert!(
            parse_shard_header_with_budget_stats(
                &mut File::open(&desc_file).unwrap(),
                &desc_file,
                straddle_desc,
            )
            .unwrap_err()
            .to_string()
            .contains("GGUF header memory budget exceeded")
        );

        // String array: straddle final live size vs old+new reallocation peak!
        let arr_file = dir.path().join("budget_str_arr.gguf");
        let items: Vec<Vec<u8>> = (0..512).map(|_| vec![b'a'; 128]).collect(); // ~70 KiB raw
        fs::write(
            &arr_file,
            build_gguf_bytes(
                32,
                &[(b"tokenizer.ggml.tokens", RawKvVal::StrArray(items))],
                &valid_t,
                true,
            ),
        )
        .unwrap();
        let (_, arr_ret, arr_peak) = parse_shard_header_with_budget_stats(
            &mut File::open(&arr_file).unwrap(),
            &arr_file,
            MAX_HEADER_BYTES,
        )
        .unwrap();
        assert!(arr_peak > arr_ret + 32_768);
        assert!(
            parse_shard_header_with_budget_stats(
                &mut File::open(&arr_file).unwrap(),
                &arr_file,
                arr_peak,
            )
            .is_ok()
        );
        let straddle_arr = arr_ret + (arr_peak - arr_ret) / 2;
        assert!(straddle_arr > arr_ret && straddle_arr < arr_peak);
        assert!(
            parse_shard_header_with_budget_stats(
                &mut File::open(&arr_file).unwrap(),
                &arr_file,
                straddle_arr,
            )
            .unwrap_err()
            .to_string()
            .contains("GGUF header memory budget exceeded")
        );

        // Sorted output serialization order preflight: source puts array BEFORE `"aaa.blob"`,
        // while sorted output puts `"aaa.blob"` BEFORE array (higher peak on output read!).
        let reorder_src = dir.path().join("reorder_src.gguf");
        let reorder_out = dir.path().join("reorder_out.gguf");
        let arr_items: Vec<Vec<u8>> = (0..256).map(|_| vec![b'b'; 128]).collect(); // ~35 KiB
        let kvs_reord = vec![
            (b"general.architecture".as_slice(), RawKvVal::Str("qwen3moe".into())),
            (b"qwen3moe.block_count".as_slice(), RawKvVal::U32(1)),
            (b"tokenizer.ggml.tokens".as_slice(), RawKvVal::StrArray(arr_items)),
            (b"aaa.big_blob".as_slice(), RawKvVal::Str("z".repeat(40_000))),
        ];
        let t_reord = vec![
            RawTensorSpec::f32_vec("token_embd.weight", 1),
            RawTensorSpec::f32_vec("output_norm.weight", 2),
            RawTensorSpec::f32_vec("blk.0.attn_q.weight", 3),
            RawTensorSpec::f32_vec("blk.0.ffn_gate.weight", 4),
        ];
        fs::write(&reorder_src, build_gguf_bytes(32, &kvs_reord, &t_reord, true)).unwrap();
        let (_, reord_shards) = inspect_model(&reorder_src).unwrap();
        let (_, _, src_peak) = parse_shard_header_with_budget_stats(
            &mut File::open(&reorder_src).unwrap(),
            &reorder_src,
            MAX_HEADER_BYTES,
        )
        .unwrap();
        // Choose a budget that fits source parse peak, but FAILS output sorted-order peak!
        let reord_err = slice_stage_gguf_with_budget(
            &reord_shards,
            0,
            1,
            SliceRole::Head,
            &reorder_out,
            SliceOptions::default(),
            src_peak + 4096,
        )
        .unwrap_err();
        assert!(
            reord_err.to_string().contains("budget exceeded"),
            "expected sorted-order output peak rejection, got: {reord_err}"
        );
    }

    #[test]
    fn enforces_completeness_upstream_qwen_mtp_qsa_inkling_floats_and_slicer_boundary() {
        let dir = TempDirGuard::new("completeness");

        // 1. Overflowing `blk.<overflow>` is rejected (NOT silently treated as global!)
        assert!(parse_block_index_checked("blk.99999999999999999999999999.attn_q.weight").is_err());

        // 2. Exact projection weight names required (bias or norm alone rejected!)
        let bias_only = dir.path().join("bias_only.gguf");
        let base_kvs = vec![
            (b"general.architecture".as_slice(), RawKvVal::Str("qwen3moe".into())),
            (b"qwen3moe.block_count".as_slice(), RawKvVal::U32(1)),
        ];
        fs::write(
            &bias_only,
            build_gguf_bytes(
                32,
                &base_kvs,
                &[
                    RawTensorSpec::f32_vec("token_embd.weight", 1),
                    RawTensorSpec::f32_vec("output_norm.weight", 2),
                    RawTensorSpec::f32_vec("blk.0.attn_q.bias", 3),
                    RawTensorSpec::f32_vec("blk.0.ffn_gate.weight", 4),
                ],
                true,
            ),
        )
        .unwrap();
        assert!(
            inspect_model(&bias_only)
                .unwrap_err()
                .to_string()
                .contains("missing required attention/SSM projection")
        );

        // 3. Bit-exact scalar float (NaN passes unchanged; +0.0 vs -0.0 and version drift rejected!)
        let flt_src = dir.path().join("float_nan.gguf");
        let flt_out = dir.path().join("float_nan_out.gguf");
        let flt_kvs = vec![
            (b"general.architecture".as_slice(), RawKvVal::Str("qwen3moe".into())),
            (b"qwen3moe.block_count".as_slice(), RawKvVal::U32(1)),
            (b"qwen3moe.nan_marker".as_slice(), RawKvVal::F32Bits(f32::NAN.to_bits())),
            (b"qwen3moe.pos_zero".as_slice(), RawKvVal::F32Bits(0.0f32.to_bits())),
        ];
        let flt_t = vec![
            RawTensorSpec::f32_vec("token_embd.weight", 1),
            RawTensorSpec::f32_vec("output_norm.weight", 2),
            RawTensorSpec::f32_vec("blk.0.attn_q.weight", 3),
            RawTensorSpec::f32_vec("blk.0.ffn_gate.weight", 4),
        ];
        fs::write(&flt_src, build_gguf_bytes(32, &flt_kvs, &flt_t, true)).unwrap();
        let (_, flt_shards) = inspect_model(&flt_src).unwrap();
        // Unchanged NaN metadata slices cleanly!
        slice_stage_gguf(&flt_shards, 0, 1, SliceRole::Head, &flt_out).unwrap();
        // Mutating +0.0 -> -0.0 or version 3 -> 2 is rejected!
        let mut neg_zero_shards = flt_shards.clone();
        neg_zero_shards[0]
            .kv
            .insert("qwen3moe.pos_zero".into(), MetadataValue::F32(-0.0));
        assert!(
            slice_stage_gguf(&neg_zero_shards, 0, 1, SliceRole::Head, &dir.path().join("nz.gguf"))
                .is_err()
        );
        let mut bad_ver_shards = flt_shards.clone();
        bad_ver_shards[0].version = 2;
        assert!(
            slice_stage_gguf(&bad_ver_shards, 0, 1, SliceRole::Head, &dir.path().join("bv.gguf"))
                .is_err()
        );

        // 4. Out-of-window routed-expert-only layer rejected in Stage slice!
        let oow_exp = dir.path().join("oow_exp.gguf");
        let oow_kvs = vec![
            (b"general.architecture".as_slice(), RawKvVal::Str("qwen3moe".into())),
            (b"qwen3moe.block_count".as_slice(), RawKvVal::U32(4)),
            (b"accord.stage.first_layer".as_slice(), RawKvVal::U32(1)),
            (b"accord.stage.end_layer".as_slice(), RawKvVal::U32(3)),
        ];
        let oow_t = vec![
            RawTensorSpec::f32_vec("blk.1.attn_q.weight", 1),
            RawTensorSpec::f32_vec("blk.1.ffn_gate.weight", 2),
            RawTensorSpec::f32_vec("blk.2.attn_q.weight", 3),
            RawTensorSpec::f32_vec("blk.2.ffn_gate.weight", 4),
            RawTensorSpec::f32_vec("blk.3.ffn_gate_exps.weight", 5), // out-of-window routed expert!
        ];
        fs::write(&oow_exp, build_gguf_bytes(32, &oow_kvs, &oow_t, true)).unwrap();
        assert!(
            inspect_model(&oow_exp)
                .unwrap_err()
                .to_string()
                .contains("unexpected trunk layer 3")
        );

        // 5. Full-range Head without interval still requires QSA indexer when QSA advertised!
        let full_head_no_qsa = dir.path().join("full_head_no_qsa.gguf");
        let fh_kvs = vec![
            (b"general.architecture".as_slice(), RawKvVal::Str("qwen4exp".into())),
            (b"qwen4exp.block_count".as_slice(), RawKvVal::U32(1)),
            (b"qwen4exp.attention.indexer.top_k".as_slice(), RawKvVal::U32(2048)),
            (b"accord.stage.first_layer".as_slice(), RawKvVal::U32(0)),
            (b"accord.stage.end_layer".as_slice(), RawKvVal::U32(1)),
        ];
        fs::write(&full_head_no_qsa, build_gguf_bytes(32, &fh_kvs, &flt_t, true)).unwrap();
        assert!(
            inspect_model(&full_head_no_qsa)
                .unwrap_err()
                .to_string()
                .contains("no QSA/indexer tensors")
        );

        // 6. Upstream Qwen MTP convention (`block_count = 5` = 4 trunk + 1 MTP at block 4)
        let ext = dir.path().join("qwen4exp_mtp.gguf");
        let kvs_ext = vec![
            (b"general.architecture".as_slice(), RawKvVal::Str("qwen4exp".into())),
            (b"qwen4exp.block_count".as_slice(), RawKvVal::U32(5)),
            (b"qwen4exp.embedding_length".as_slice(), RawKvVal::U32(4096)),
            (b"qwen4exp.hyper_connection.count".as_slice(), RawKvVal::U32(4)),
            (b"qwen4exp.full_attention_interval".as_slice(), RawKvVal::U32(2)),
            (b"qwen4exp.attention.indexer.top_k".as_slice(), RawKvVal::U32(2048)),
            (b"qwen4exp.nextn_predict_layers".as_slice(), RawKvVal::U32(1)),
        ];
        let mut t_ext = vec![
            RawTensorSpec::f32_vec("token_embd.weight", 1),
            RawTensorSpec::f32_vec("output_norm.weight", 2),
            RawTensorSpec::f32_vec("per_layer_token_embd.weight", 9),
        ];
        for l in 0..4 {
            t_ext.push(RawTensorSpec::f32_vec(format!("blk.{l}.attn_q.weight"), 3));
            t_ext.push(RawTensorSpec::f32_vec(format!("blk.{l}.ffn_gate.weight"), 4));
            if l == 1 {
                t_ext.push(RawTensorSpec::f32_vec("blk.1.ple_key.weight", 10));
            }
            if (l + 1) % 2 == 0 {
                t_ext.push(RawTensorSpec::f32_vec(format!("blk.{l}.indexer.k_proj.weight"), 5));
            }
        }
        t_ext.push(RawTensorSpec::f32_vec("blk.4.attn_q.weight", 6));
        t_ext.push(RawTensorSpec::f32_vec("blk.4.ffn_gate.weight", 7));
        t_ext.push(RawTensorSpec::f32_vec("blk.4.nextn.eh_proj.weight", 8));
        fs::write(&ext, build_gguf_bytes(32, &kvs_ext, &t_ext, true)).unwrap();

        let (sum, shards) = inspect_model(&ext).unwrap();
        assert!(sum.is_complete_model());
        assert_eq!(sum.n_layers, 4);
        assert_eq!(sum.max_ple_layer, Some(1));
        assert_eq!(sum.dictionary_table_bytes, 128);
        assert_eq!(resolve_shard_n_layers(&shards).unwrap(), 4);
        assert_eq!(
            classify_shard_tensor(&shards, "blk.4.attn_q.weight").unwrap(),
            TensorPlacement::HeadOwned
        );
        assert_eq!(
            classify_shard_tensor(&shards, "blk.3.attn_q.weight").unwrap(),
            TensorPlacement::TrunkLayer(3)
        );
        assert_eq!(sum.head_and_embed_bytes, 640);

        let head_out = dir.path().join("ext_head.gguf");
        let stage_out = dir.path().join("ext_stage.gguf");
        let est_h = estimate_exact_slice_gguf_bytes(&shards, 0, 2, SliceRole::Head, 4).unwrap();
        let est_s = estimate_exact_slice_gguf_bytes(&shards, 2, 4, SliceRole::Stage, 4).unwrap();
        let h_st = slice_stage_gguf(&shards, 0, 2, SliceRole::Head, &head_out).unwrap();
        let s_st = slice_stage_gguf(&shards, 2, 4, SliceRole::Stage, &stage_out).unwrap();
        assert_eq!(h_st.bytes_written, est_h);
        assert_eq!(s_st.bytes_written, est_s);

        // 7. Inkling Variant B & Variant A physical upper bounds
        let out_bad = dir.path().join("out_bad.gguf");
        let ink = dir.path().join("inkling2.gguf");
        let kvs_ink = vec![
            (b"general.architecture".as_slice(), RawKvVal::Str("inkling2".into())),
            (b"inkling2.block_count".as_slice(), RawKvVal::U32(10)),
            (b"inkling2.loop.core_start".as_slice(), RawKvVal::U32(2)),
            (b"inkling2.loop.core_end".as_slice(), RawKvVal::U32(4)),
            (b"inkling2.num_loops".as_slice(), RawKvVal::U32(3)),
        ];
        let mut t_ink = vec![
            RawTensorSpec::f32_vec("token_embd.weight", 1),
            RawTensorSpec::f32_vec("output_norm_query.weight", 2),
        ];
        for l in 0..6 {
            t_ink.push(RawTensorSpec::f32_vec(format!("blk.{l}.attn_q.weight"), 3));
            t_ink.push(RawTensorSpec::f32_vec(format!("blk.{l}.ffn_gate_up_exps.weight"), 4));
        }
        fs::write(&ink, build_gguf_bytes(32, &kvs_ink, &t_ink, true)).unwrap();
        let (ink_sum, ink_shards) = inspect_model(&ink).unwrap();
        assert_eq!(ink_sum.n_layers, 6);
        slice_stage_gguf(&ink_shards, 4, 6, SliceRole::Stage, &dir.path().join("ink_4_6.gguf"))
            .unwrap();
        assert!(
            slice_stage_gguf(&ink_shards, 4, 7, SliceRole::Stage, &out_bad)
                .unwrap_err()
                .to_string()
                .contains("exceeds model physical n_layers 6")
        );

        let bad_ink = dir.path().join("bad_inkling2.gguf");
        let bad_ink_kvs = vec![
            (b"general.architecture".as_slice(), RawKvVal::Str("inkling2".into())),
            (b"inkling2.block_count".as_slice(), RawKvVal::U32(3)),
            (b"inkling2.loop.core_start".as_slice(), RawKvVal::U32(2)),
            (b"inkling2.loop.core_end".as_slice(), RawKvVal::U32(4)),
            (b"inkling2.num_loops".as_slice(), RawKvVal::U32(3)),
        ];
        fs::write(&bad_ink, build_gguf_bytes(32, &bad_ink_kvs, &t_ink, true)).unwrap();
        assert!(
            inspect_model(&bad_ink)
                .unwrap_err()
                .to_string()
                .contains("smaller than loop expansion")
        );

        // 8. Untied head & tampered descriptor rejection directly through public slicer
        let untied = dir.path().join("untied_no_out.gguf");
        let untied_kvs = vec![
            (b"general.architecture".as_slice(), RawKvVal::Str("qwen3moe".into())),
            (b"qwen3moe.block_count".as_slice(), RawKvVal::U32(1)),
            (b"general.tie_word_embeddings".as_slice(), RawKvVal::Bool(false)),
        ];
        fs::write(&untied, build_gguf_bytes(32, &untied_kvs, &flt_t, true)).unwrap();
        let raw_untied = parse_shard_header(&untied).unwrap();
        assert!(
            slice_stage_gguf(&[raw_untied], 0, 1, SliceRole::Head, &out_bad)
                .unwrap_err()
                .to_string()
                .contains("output.weight")
        );

        let mut tampered_off = shards.clone();
        tampered_off[0].tensors[0].offset_in_data = 32;
        assert!(
            slice_stage_gguf(&tampered_off, 0, 2, SliceRole::Head, &out_bad)
                .unwrap_err()
                .to_string()
                .contains("does not match pinned shard")
        );

        // 9. Omitted `{arch}.block_count` + LFM2 `shortconv.in_proj.weight` + multi-shard output basename rejection
        let no_bc = dir.path().join("no_block_count.gguf");
        let no_bc_kvs = vec![(b"general.architecture".as_slice(), RawKvVal::Str("lfm2".into()))];
        let mut no_bc_t = vec![
            RawTensorSpec::f32_vec("token_embd.weight", 1),
            RawTensorSpec::f32_vec("output_norm.weight", 2),
        ];
        for l in 0..4 {
            no_bc_t.push(RawTensorSpec::f32_vec(format!("blk.{l}.shortconv.in_proj.weight"), 3));
            no_bc_t.push(RawTensorSpec::f32_vec(format!("blk.{l}.ffn_gate.weight"), 4));
        }
        fs::write(&no_bc, build_gguf_bytes(32, &no_bc_kvs, &no_bc_t, true)).unwrap();
        let (lfm_sum, lfm_shards) = inspect_model(&no_bc).unwrap();
        assert_eq!(lfm_sum.n_layers, 4);
        assert!(lfm_sum.is_complete_model());
        let lfm_head = dir.path().join("lfm_head_0_2.gguf");
        let est_lfm = estimate_exact_slice_gguf_bytes(&lfm_shards, 0, 2, SliceRole::Head, 4).unwrap();
        let lfm_st = slice_stage_gguf(&lfm_shards, 0, 2, SliceRole::Head, &lfm_head).unwrap();
        assert_eq!(lfm_st.bytes_written, est_lfm);
        let (reopened_head, _) = inspect_model(&lfm_head).unwrap();
        assert_eq!(reopened_head.n_layers, 4);
        assert!(!reopened_head.is_complete_model());

        let split_named_out = dir.path().join("stage-00001-of-00002.gguf");
        assert!(
            slice_stage_gguf(&lfm_shards, 2, 4, SliceRole::Stage, &split_named_out)
                .unwrap_err()
                .to_string()
                .contains("multi-shard split filename")
        );
    }

    #[test]
    fn metadata_only_unpadded_zero_tensor_shard_inspects_and_slices_cleanly() {
        let dir = TempDirGuard::new("meta_only_shard1");
        let s1 = dir.path().join("Model-00001-of-00002.gguf");
        let s2 = dir.path().join("Model-00002-of-00002.gguf");

        // Shard 1: metadata-only (`n_tensors = 0`) with NO trailing 32-byte alignment padding
        // (matching `llama-gguf-split` / multi-shard releases where `align_up(r.pos, 32) > file_len`).
        let mut raw_s1 = Vec::new();
        raw_s1.extend_from_slice(b"GGUF");
        raw_s1.extend_from_slice(&3u32.to_le_bytes());
        raw_s1.extend_from_slice(&0u64.to_le_bytes()); // n_tensors = 0
        raw_s1.extend_from_slice(&6u64.to_le_bytes()); // n_kv = 6
        let write_kv_str = |buf: &mut Vec<u8>, k: &[u8], v: &str| {
            write_gguf_string(buf, k);
            buf.extend_from_slice(&8u32.to_le_bytes());
            write_gguf_string(buf, v.as_bytes());
        };
        let write_kv_u16 = |buf: &mut Vec<u8>, k: &[u8], v: u16| {
            write_gguf_string(buf, k);
            buf.extend_from_slice(&2u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        };
        let write_kv_u32 = |buf: &mut Vec<u8>, k: &[u8], v: u32| {
            write_gguf_string(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        };
        write_kv_str(&mut raw_s1, b"general.architecture", "qwen3moe");
        write_kv_u32(&mut raw_s1, b"qwen3moe.block_count", 2);
        write_kv_u32(&mut raw_s1, b"qwen3moe.embedding_length", 64);
        write_kv_u16(&mut raw_s1, b"split.no", 0);
        write_kv_u16(&mut raw_s1, b"split.count", 2);
        write_kv_u32(&mut raw_s1, b"split.tensors.count", 6);
        assert_ne!(
            raw_s1.len() % 32,
            0,
            "test requires unpadded metadata-only shard length ({}) not divisible by 32",
            raw_s1.len()
        );
        fs::write(&s1, &raw_s1).unwrap();

        // Shard 2: holds all model tensors.
        let s2_kvs = vec![
            (b"split.no".as_slice(), RawKvVal::U32(1)),
            (b"split.count".as_slice(), RawKvVal::U32(2)),
            (b"split.tensors.count".as_slice(), RawKvVal::U32(6)),
        ];
        let s2_tensors = vec![
            RawTensorSpec::f32_vec("token_embd.weight", 1),
            RawTensorSpec::f32_vec("output_norm.weight", 2),
            RawTensorSpec::f32_vec("blk.0.attn_q.weight", 3),
            RawTensorSpec::f32_vec("blk.0.ffn_gate_exps.weight", 4),
            RawTensorSpec::f32_vec("blk.1.attn_q.weight", 5),
            RawTensorSpec::f32_vec("blk.1.ffn_gate_exps.weight", 6),
        ];
        fs::write(&s2, build_gguf_bytes(32, &s2_kvs, &s2_tensors, true)).unwrap();

        let parsed_s1 = parse_shard_header(&s1).unwrap();
        assert!(parsed_s1.tensors.is_empty());
        assert_eq!(parsed_s1.data_base, raw_s1.len() as u64);

        let (sum, shards) = inspect_model(&s1).unwrap();
        assert_eq!(sum.arch, "qwen3moe");
        assert_eq!(sum.n_layers, 2);
        assert!(sum.is_complete_model());
        assert_eq!(shards.len(), 2);

        let head_out = dir.path().join("head_0_1.gguf");
        let tail_out = dir.path().join("tail_1_2.gguf");
        slice_stage_gguf(&shards, 0, 1, SliceRole::Head, &head_out).unwrap();
        slice_stage_gguf(&shards, 1, 2, SliceRole::Stage, &tail_out).unwrap();
        assert!(head_out.is_file() && tail_out.is_file());

        // Non-empty (`n_tensors > 0`) shard with truncated pre-data alignment padding MUST still fail.
        let trunc = dir.path().join("truncated_nonzero.gguf");
        let full_s2 = fs::read(&s2).unwrap();
        let parsed_s2 = parse_shard_header(&s2).unwrap();
        fs::write(&trunc, &full_s2[..(parsed_s2.data_base as usize - 1)]).unwrap();
        assert!(
            parse_shard_header(&trunc)
                .unwrap_err()
                .to_string()
                .contains("exceeds file length")
        );
    }

    #[test]
    fn tail_slice_keeps_output_head_and_tokenizer_while_stripping_dictionary() {
        let dir = TempDirGuard::new("tail_slice_role");
        let src = dir.path().join("full.gguf");
        let kvs = vec![
            (
                b"general.architecture".as_slice(),
                RawKvVal::Str("qwen4exp".to_string()),
            ),
            (b"qwen4exp.block_count".as_slice(), RawKvVal::U32(3)),
            (b"qwen4exp.nextn_predict_layers".as_slice(), RawKvVal::U32(1)),
            (b"qwen4exp.embedding_length".as_slice(), RawKvVal::U32(64)),
            (
                b"tokenizer.ggml.model".as_slice(),
                RawKvVal::Str("gpt2".to_string()),
            ),
        ];
        let tensors = vec![
            RawTensorSpec::f32_vec("token_embd.weight", 1),
            RawTensorSpec::f32_vec("per_layer_token_embd.weight", 2),
            RawTensorSpec::f32_vec("output_hc_norm.weight", 3),
            RawTensorSpec::f32_vec("output.weight", 4),
            RawTensorSpec::f32_vec("blk.0.attn_q.weight", 5),
            RawTensorSpec::f32_vec("blk.0.ffn_gate_exps.weight", 6),
            RawTensorSpec::f32_vec("blk.1.attn_q.weight", 7),
            RawTensorSpec::f32_vec("blk.1.ffn_gate_exps.weight", 8),
            RawTensorSpec::f32_vec("blk.2.nextn.eh_proj.weight", 9),
        ];
        fs::write(&src, build_gguf_bytes(32, &kvs, &tensors, true)).unwrap();

        let (sum, shards) = inspect_model(&src).unwrap();
        assert_eq!(sum.n_layers, 2);
        assert!(sum.is_complete_model());
        assert!(sum.dictionary_table_bytes > 0);
        // Verify split TailOutput accounting: embed_bytes = token_embd.weight (128B),
        // output_head_bytes = output_hc_norm + output + blk.2.nextn (3*128B = 384B),
        // and head_and_embed_bytes == embed_bytes + output_head_bytes.
        assert_eq!(sum.embed_bytes, 128);
        assert_eq!(sum.output_head_bytes, 384);
        assert!(!sum.tied_word_embeddings);
        assert!(sum.has_mtp_nextn);
        assert_eq!(sum.effective_tail_output_bytes(false), 512);
        assert_eq!(sum.effective_tail_output_bytes(true), 384);
        assert_eq!(sum.head_and_embed_bytes, sum.embed_bytes + sum.output_head_bytes);

        // Tied-embedding model (output.weight absent, only output_norm.weight + token_embd.weight):
        // Tail charges output_norm + tied token_embd when !is_head, and avoids double-counting when is_head.
        let tied_src = dir.path().join("tied_src.gguf");
        let tied_kvs = vec![
            (
                b"general.architecture".as_slice(),
                RawKvVal::Str("qwen3".to_string()),
            ),
            (b"qwen3.block_count".as_slice(), RawKvVal::U32(2)),
            (b"qwen3.embedding_length".as_slice(), RawKvVal::U32(64)),
        ];
        let tied_tensors = vec![
            RawTensorSpec::f32_vec("token_embd.weight", 1),
            RawTensorSpec::f32_vec("output_norm.weight", 2),
            RawTensorSpec::f32_vec("blk.0.attn_q.weight", 3),
            RawTensorSpec::f32_vec("blk.0.ffn_gate.weight", 4),
            RawTensorSpec::f32_vec("blk.1.attn_q.weight", 5),
            RawTensorSpec::f32_vec("blk.1.ffn_gate.weight", 6),
        ];
        fs::write(&tied_src, build_gguf_bytes(32, &tied_kvs, &tied_tensors, true)).unwrap();
        let (tied_sum, _) = inspect_model(&tied_src).unwrap();
        assert!(tied_sum.tied_word_embeddings);
        assert_eq!(tied_sum.embed_bytes, 128);
        assert_eq!(tied_sum.output_head_bytes, 128);
        assert_eq!(tied_sum.effective_tail_output_bytes(false), 256);
        assert_eq!(tied_sum.effective_tail_output_bytes(true), 128);

        // SliceRole::Tail requires end_layer == physical_layers (2) and first_layer > 0.
        let bad_out = dir.path().join("bad_tail.gguf");
        assert!(slice_stage_gguf(&shards, 0, 2, SliceRole::Tail, &bad_out).is_err());
        assert!(slice_stage_gguf(&shards, 0, 1, SliceRole::Tail, &bad_out).is_err());

        let tail_out = dir.path().join("tail_1_2.gguf");
        let est = estimate_exact_slice_gguf_bytes(&shards, 1, 2, SliceRole::Tail, 2).unwrap();
        let stats = slice_stage_gguf(&shards, 1, 2, SliceRole::Tail, &tail_out).unwrap();
        assert_eq!(stats.total_bytes_written, est);

        let parsed_tail = parse_shard_header(&tail_out).unwrap();
        assert!(parsed_tail.kv.contains_key("tokenizer.ggml.model"));
        let names: Vec<&str> = parsed_tail.tensors.iter().map(|t| t.name.as_str()).collect();
        assert!(names.contains(&"output.weight"));
        assert!(names.contains(&"output_hc_norm.weight"));
        assert!(names.contains(&"token_embd.weight"));
        assert!(names.contains(&"blk.2.nextn.eh_proj.weight"));
        assert!(names.contains(&"blk.1.attn_q.weight"));
        assert!(!names.contains(&"blk.0.attn_q.weight"));
        assert!(!names.contains(&"per_layer_token_embd.weight"));

        let (tail_sum, _) = inspect_model(&tail_out).unwrap();
        assert!(!tail_sum.is_complete_model());
        assert_eq!(tail_sum.dictionary_table_bytes, 0);
        assert!(tail_sum.head_and_embed_bytes > 0);

        // SliceRole::Stage on the final layer range (HeadOutput remote stage) excludes
        // output.weight, output_norm/output_hc_norm, token_embd, MTP, dictionaries, and bulky
        // tokenizer arrays while setting `tokenizer.ggml.model = "no_vocab"`.
        let stage_out = dir.path().join("stage_1_2.gguf");
        let est_stage = estimate_exact_slice_gguf_bytes(&shards, 1, 2, SliceRole::Stage, 2).unwrap();
        let stage_stats = slice_stage_gguf(&shards, 1, 2, SliceRole::Stage, &stage_out).unwrap();
        assert_eq!(stage_stats.total_bytes_written, est_stage);
        let parsed_stage = parse_shard_header(&stage_out).unwrap();
        assert_eq!(
            parsed_stage
                .kv
                .get("tokenizer.ggml.model")
                .and_then(MetadataValue::as_str),
            Some("no_vocab")
        );
        assert!(
            !parsed_stage.kv.contains_key("tokenizer.ggml.tokens"),
            "SliceRole::Stage must strip bulky tokenizer arrays"
        );
        let stage_names: Vec<&str> = parsed_stage
            .tensors
            .iter()
            .map(|t| t.name.as_str())
            .collect();
        assert!(stage_names.contains(&"blk.1.attn_q.weight"));
        assert!(!stage_names.contains(&"blk.0.attn_q.weight"));
        assert!(!stage_names.contains(&"output.weight"));
        assert!(!stage_names.contains(&"output_hc_norm.weight"));
        assert!(!stage_names.contains(&"output_norm.weight"));
        assert!(!stage_names.contains(&"token_embd.weight"));
        assert!(!stage_names.contains(&"blk.2.nextn.eh_proj.weight"));
        assert!(!stage_names.contains(&"per_layer_token_embd.weight"));
        let (stage_sum, _) = inspect_model(&stage_out).unwrap();
        assert!(!stage_sum.is_complete_model());
        assert_eq!(stage_sum.head_and_embed_bytes, 0);
        assert_eq!(stage_sum.output_head_bytes, 0);
        assert_eq!(stage_sum.dictionary_table_bytes, 0);
        assert!(stage_stats.total_bytes_written < stats.total_bytes_written);
    }

    #[test]
    fn microbench_250k_string_array_parse() {
        let dir = TempDirGuard::new("bench_250k");
        let path = dir.path().join("vocab_250k.gguf");
        let n_tokens = 250_000usize;
        let items: Vec<Vec<u8>> = (0..n_tokens)
            .map(|i| format!("tok_{i:06}_abcdefghijklmno").into_bytes())
            .collect();
        let kvs = vec![
            (b"general.architecture".as_slice(), RawKvVal::Str("qwen3moe".into())),
            (b"qwen3moe.block_count".as_slice(), RawKvVal::U32(1)),
            (b"tokenizer.ggml.tokens".as_slice(), RawKvVal::StrArray(items)),
        ];
        let tensors = vec![
            RawTensorSpec::f32_vec("token_embd.weight", 1),
            RawTensorSpec::f32_vec("output_norm.weight", 2),
            RawTensorSpec::f32_vec("blk.0.attn_q.weight", 3),
            RawTensorSpec::f32_vec("blk.0.ffn_gate.weight", 4),
        ];
        let bytes = build_gguf_bytes(32, &kvs, &tensors, true);
        fs::write(&path, &bytes).unwrap();

        // Warm OS page cache once, then time 3 parses and report median.
        let parsed0 = parse_shard_header(&path).unwrap();
        assert_eq!(parsed0.tensors.len(), 4);
        let mut times_ms = Vec::new();
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            let parsed = parse_shard_header(&path).unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            match parsed.kv.get("tokenizer.ggml.tokens") {
                Some(MetadataValue::Array { elem_type: 8, len, .. }) => {
                    assert_eq!(*len, n_tokens as u64);
                }
                other => panic!("unexpected tokens value: {other:?}"),
            }
            times_ms.push(dt);
        }
        times_ms.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "[BENCH HOST-09] 250k string array ({:.2} MiB file): median={:.2} ms (runs={times_ms:?})",
            bytes.len() as f64 / (1024.0 * 1024.0),
            times_ms[1]
        );
    }

    #[test]
    fn head_embed_and_untied_non_mtp_tail_omit_dead_tensors_and_match_estimates() {
        let dir = TempDirGuard::new("head_embed_tail_trim");

        // 1. Untied model with embedded MTP: HeadEmbed strips output/MTP, Head keeps them,
        //    Tail keeps token_embd because embedded MTP is present.
        let mtp_src = dir.path().join("untied_mtp.gguf");
        let mtp_kvs = vec![
            (b"general.architecture".as_slice(), RawKvVal::Str("qwen35moe".into())),
            (b"general.tie_word_embeddings".as_slice(), RawKvVal::Bool(false)),
            (b"qwen35moe.block_count".as_slice(), RawKvVal::U32(3)),
            (b"qwen35moe.nextn_predict_layers".as_slice(), RawKvVal::U32(1)),
            (b"qwen35moe.embedding_length".as_slice(), RawKvVal::U32(64)),
            (b"tokenizer.ggml.model".as_slice(), RawKvVal::Str("gpt2".into())),
        ];
        let mtp_tensors = vec![
            RawTensorSpec::f32_vec("token_embd.weight", 1),
            RawTensorSpec::f32_vec("per_layer_token_embd.weight", 2),
            RawTensorSpec::f32_vec("output_norm.weight", 3),
            RawTensorSpec::f32_vec("output.weight", 4),
            RawTensorSpec::f32_vec("blk.0.attn_q.weight", 5),
            RawTensorSpec::f32_vec("blk.0.ffn_gate.weight", 6),
            RawTensorSpec::f32_vec("blk.1.attn_q.weight", 7),
            RawTensorSpec::f32_vec("blk.1.ffn_gate.weight", 8),
            RawTensorSpec::f32_vec("blk.2.nextn.eh_proj.weight", 9),
        ];
        fs::write(&mtp_src, build_gguf_bytes(32, &mtp_kvs, &mtp_tensors, true)).unwrap();
        let (mtp_sum, mtp_shards) = inspect_model(&mtp_src).unwrap();
        assert_eq!(mtp_sum.effective_tail_output_bytes(false), 384 + 128);

        assert!(
            slice_stage_gguf(&mtp_shards, 0, 2, SliceRole::HeadEmbed, &dir.path().join("bad_he.gguf"))
                .is_err()
        );
        let he_out = dir.path().join("mtp_head_embed.gguf");
        let he_est = estimate_exact_slice_gguf_bytes(&mtp_shards, 0, 1, SliceRole::HeadEmbed, 2).unwrap();
        let he_st = slice_stage_gguf(&mtp_shards, 0, 1, SliceRole::HeadEmbed, &he_out).unwrap();
        assert_eq!(he_st.total_bytes_written, he_est);
        let he_names: Vec<String> = parse_shard_header(&he_out)
            .unwrap()
            .tensors
            .into_iter()
            .map(|t| t.name)
            .collect();
        assert!(he_names.iter().any(|n| n == "token_embd.weight"));
        assert!(he_names.iter().any(|n| n == "per_layer_token_embd.weight"));
        assert!(!he_names.iter().any(|n| n == "output.weight" || n == "output_norm.weight" || n.contains("nextn")));
        let (he_sum, _) = inspect_model(&he_out).unwrap();
        assert_eq!(he_sum.output_head_bytes, 0);
        assert!(he_sum.embed_bytes > 0);

        let ho_out = dir.path().join("mtp_head_output.gguf");
        let ho_est = estimate_exact_slice_gguf_bytes(&mtp_shards, 0, 1, SliceRole::Head, 2).unwrap();
        let ho_st = slice_stage_gguf(&mtp_shards, 0, 1, SliceRole::Head, &ho_out).unwrap();
        assert_eq!(ho_st.total_bytes_written, ho_est);
        assert!(ho_st.total_bytes_written > he_st.total_bytes_written);
        let ho_names: Vec<String> = parse_shard_header(&ho_out)
            .unwrap()
            .tensors
            .into_iter()
            .map(|t| t.name)
            .collect();
        assert!(ho_names.iter().any(|n| n == "output.weight"));
        assert!(ho_names.iter().any(|n| n == "blk.2.nextn.eh_proj.weight"));

        // 2. Untied model without MTP: Tail omits token_embd.weight and matches effective_tail_output_bytes.
        let plain_src = dir.path().join("untied_plain.gguf");
        let plain_kvs = vec![
            (b"general.architecture".as_slice(), RawKvVal::Str("qwen3".into())),
            (b"general.tie_word_embeddings".as_slice(), RawKvVal::Bool(false)),
            (b"qwen3.block_count".as_slice(), RawKvVal::U32(2)),
            (b"qwen3.embedding_length".as_slice(), RawKvVal::U32(64)),
            (b"tokenizer.ggml.model".as_slice(), RawKvVal::Str("gpt2".into())),
        ];
        let plain_tensors = vec![
            RawTensorSpec::f32_vec("token_embd.weight", 1),
            RawTensorSpec::f32_vec("output_norm.weight", 2),
            RawTensorSpec::f32_vec("output.weight", 3),
            RawTensorSpec::f32_vec("blk.0.attn_q.weight", 4),
            RawTensorSpec::f32_vec("blk.0.ffn_gate.weight", 5),
            RawTensorSpec::f32_vec("blk.1.attn_q.weight", 6),
            RawTensorSpec::f32_vec("blk.1.ffn_gate.weight", 7),
        ];
        fs::write(&plain_src, build_gguf_bytes(32, &plain_kvs, &plain_tensors, true)).unwrap();
        let (plain_sum, plain_shards) = inspect_model(&plain_src).unwrap();
        assert!(!plain_sum.tied_word_embeddings);
        assert!(!plain_sum.has_mtp_nextn);
        assert_eq!(plain_sum.effective_tail_output_bytes(false), plain_sum.output_head_bytes);
        assert_eq!(plain_sum.effective_tail_output_bytes(true), plain_sum.output_head_bytes);

        let tail_out = dir.path().join("plain_tail.gguf");
        let tail_est = estimate_exact_slice_gguf_bytes(&plain_shards, 1, 2, SliceRole::Tail, 2).unwrap();
        let tail_st = slice_stage_gguf(&plain_shards, 1, 2, SliceRole::Tail, &tail_out).unwrap();
        assert_eq!(tail_st.total_bytes_written, tail_est);
        let tail_names: Vec<String> = parse_shard_header(&tail_out)
            .unwrap()
            .tensors
            .into_iter()
            .map(|t| t.name)
            .collect();
        assert!(tail_names.iter().any(|n| n == "output.weight"));
        assert!(tail_names.iter().any(|n| n == "output_norm.weight"));
        assert!(!tail_names.iter().any(|n| n == "token_embd.weight"));
        let (tail_sum, _) = inspect_model(&tail_out).unwrap();
        assert_eq!(tail_sum.embed_bytes, 0);
        assert_eq!(tail_sum.output_head_bytes, plain_sum.output_head_bytes);
    }
}
