//! Architecture-neutral, constant-memory (~16 MiB) GGUF v3 contiguous stage slicer.
//!
//! Guarantees:
//! - Re-parses & pins every source shard handle at the public boundary under one shared 128 MiB
//!   [`HeaderBudget`] (bit-exact float & version comparison; immune to stale/mutated descriptors).
//! - Runs the exact same role-aware geometry & completeness checks as `inspect_model` before
//!   creating `.part`, using borrowed metadata (zero tokenizer cloning) and simulating the exact
//!   reader peak in sorted serialization order (`<= 128 MiB`).
//! - Handle-pinned `.part` write -> `sync_all()` -> rewind & SHA-256 verification -> handle-based
//!   atomic/no-clobber publication with strict source anti-alias protection.
//! - Strict `ggml`-compatible contiguous tensor offsets AND trailing `alignment`-boundary
//!   zero-padding after the final tensor.

use crate::fs_safety::{
    create_exclusive_part_file, ensure_output_does_not_alias_sources, file_identity,
    file_identity_handle, publish_staged_part,
};
#[cfg(test)]
use crate::fs_safety::PublishTestHooks;
use crate::geometry::{
    TensorRoleClass, ValidationScope, resolve_model_geometry, shards_tail_needs_embed,
    validate_role_completeness, validate_split_metadata,
};
use crate::header::{
    GGUF_MAGIC, MAX_HEADER_BYTES, MAX_KV_COUNT, MAX_TENSOR_COUNT, MetadataValue, ParsedShard,
    TensorEntry, align_up, parse_shard_header_from_file_with_budget,
    simulate_reader_header_peak_bytes, validate_alignment, validate_gguf_key,
};
use crate::model::is_multi_shard_filename;
use crate::reader::HeaderBudget;
use crate::sha256::{Sha256Hasher, compute_reader_size_and_sha256};
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const COPY_CHUNK: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceRole {
    /// Prefix stage (`0..end_layer`) with output head (`HeadOutput` or single-stage): keeps
    /// `token_embd`, `output*`, dictionaries, MTP blocks, `tokenizer.*`, and `blk.0..end_layer`.
    Head,
    /// Embed-only prefix stage (`0..end_layer`, `end_layer < physical_layers`) when output is on
    /// `Tail`: keeps `token_embd`, dictionaries, `tokenizer.*`, and `blk.0..end_layer`.
    HeadEmbed,
    /// Middle (or HeadOutput tail) stage (`first_layer > 0`): keeps ONLY trunk
    /// `blk.first_layer..end_layer`, stripping `split.*` and `tokenizer.*` arrays.
    Stage,
    /// `ACRD 0.6` `TailOutput` final stage (`first_layer > 0 && end_layer == physical_layers`):
    /// keeps `blk.first_layer..end_layer`, output/head globals, MTP blocks, `tokenizer.*`, and
    /// `token_embd` only when embeddings are tied or embedded MTP is present.
    Tail,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceOptions {
    pub overwrite: bool,
    pub verify_output_sha256: bool,
}

impl Default for SliceOptions {
    fn default() -> Self {
        Self {
            overwrite: false,
            verify_output_sha256: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SliceStats {
    pub tensors_written: usize,
    pub bytes_written: u64,
    pub total_bytes_written: u64,
    pub output_sha256: [u8; 32],
}

/// Conservative upper-bound estimate of GGUF header + descriptor + per-tensor alignment padding
/// overhead for a sliced stage file containing `n_tensors` tensors.
pub fn estimate_stage_gguf_overhead_bytes(n_tensors: usize, alignment: u64) -> Result<u64> {
    let align = validate_alignment(alignment)?;
    let nt = u64::try_from(n_tensors).context("tensor count exceeds u64")?;
    let desc_and_pad = nt
        .checked_mul(128u64.checked_add(align - 1).context("alignment pad overflow")?)
        .context("stage overhead estimate overflow")?;
    let total = 65_536u64
        .checked_add(desc_and_pad)
        .context("stage overhead estimate overflow")?;
    align_up(total, align)
}

/// Computes the exact byte-for-byte GGUF v3 file size produced by [`slice_stage_gguf`] using
/// `accord-gguf`'s single authoritative geometry & MTP tensor classifier.
pub fn estimate_exact_slice_gguf_bytes(
    shards: &[ParsedShard],
    first_layer: usize,
    end_layer: usize,
    role: SliceRole,
    expected_n_layers: usize,
) -> Result<u64> {
    crate::slice_size::SliceSizeIndex::build(shards, expected_n_layers)?
        .estimate(first_layer, end_layer, role)
}

/// Slices a contiguous stage GGUF using safe defaults (`overwrite = false`, SHA-256 verified).
pub fn slice_stage_gguf(
    shards: &[ParsedShard],
    first_layer: usize,
    end_layer: usize,
    role: SliceRole,
    out_path: &Path,
) -> Result<SliceStats> {
    slice_stage_gguf_with_opts(
        shards,
        first_layer,
        end_layer,
        role,
        out_path,
        SliceOptions::default(),
    )
}

/// Slices a contiguous stage GGUF with explicit overwrite and post-write verification controls.
pub fn slice_stage_gguf_with_opts(
    shards: &[ParsedShard],
    first_layer: usize,
    end_layer: usize,
    role: SliceRole,
    out_path: &Path,
    opts: SliceOptions,
) -> Result<SliceStats> {
    #[cfg(test)]
    {
        slice_stage_gguf_inner(
            shards,
            first_layer,
            end_layer,
            role,
            out_path,
            opts,
            MAX_HEADER_BYTES,
            &PublishTestHooks::default(),
        )
    }
    #[cfg(not(test))]
    {
        slice_stage_gguf_inner(shards, first_layer, end_layer, role, out_path, opts, MAX_HEADER_BYTES)
    }
}

#[cfg(test)]
pub(crate) fn slice_stage_gguf_with_hooks(
    shards: &[ParsedShard],
    first_layer: usize,
    end_layer: usize,
    role: SliceRole,
    out_path: &Path,
    opts: SliceOptions,
    hooks: &PublishTestHooks<'_>,
) -> Result<SliceStats> {
    slice_stage_gguf_inner(
        shards,
        first_layer,
        end_layer,
        role,
        out_path,
        opts,
        MAX_HEADER_BYTES,
        hooks,
    )
}

#[cfg(test)]
pub(crate) fn slice_stage_gguf_with_budget(
    shards: &[ParsedShard],
    first_layer: usize,
    end_layer: usize,
    role: SliceRole,
    out_path: &Path,
    opts: SliceOptions,
    max_header_bytes: u64,
) -> Result<SliceStats> {
    slice_stage_gguf_inner(
        shards,
        first_layer,
        end_layer,
        role,
        out_path,
        opts,
        max_header_bytes,
        &PublishTestHooks::default(),
    )
}

fn kv_maps_eq_exact(
    a: &BTreeMap<String, MetadataValue>,
    b: &BTreeMap<String, MetadataValue>,
) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|((ka, va), (kb, vb))| ka == kb && va.eq_exact(vb))
}

fn slice_stage_gguf_inner(
    shards: &[ParsedShard],
    first_layer: usize,
    end_layer: usize,
    role: SliceRole,
    out_path: &Path,
    opts: SliceOptions,
    max_header_bytes: u64,
    #[cfg(test)] hooks: &PublishTestHooks<'_>,
) -> Result<SliceStats> {
    validate_split_metadata(shards)?;
    ensure!(
        first_layer < end_layer,
        "invalid layer range {first_layer}..{end_layer}"
    );
    match role {
        SliceRole::Head | SliceRole::HeadEmbed => ensure!(
            first_layer == 0,
            "Head slice requires first_layer == 0 (got {first_layer})"
        ),
        SliceRole::Stage | SliceRole::Tail => ensure!(
            first_layer > 0,
            "non-Head slice requires first_layer > 0 (use SliceRole::Head for layer 0)"
        ),
    }

    let mut budget = HeaderBudget::new(max_header_bytes);
    let mut protected_paths: Vec<PathBuf> = Vec::new();
    protected_paths
        .try_reserve_exact(shards.len())
        .context("failed to reserve source path list")?;
    let mut source_files: Vec<File> = Vec::new();
    source_files
        .try_reserve_exact(shards.len())
        .context("failed to reserve source handles")?;
    let mut verified_shards: Vec<ParsedShard> = Vec::new();
    verified_shards
        .try_reserve_exact(shards.len())
        .context("failed to reserve verified shard headers")?;

    for sh in shards {
        let mut file = File::open(&sh.path)
            .with_context(|| format!("failed to open source shard {}", sh.path.display()))?;
        let handle_id = file_identity_handle(&file)?;
        let verified = parse_shard_header_from_file_with_budget(&mut file, &sh.path, &mut budget)?;

        ensure!(
            sh.version == verified.version
                && sh.file_len == verified.file_len
                && sh.data_base == verified.data_base
                && sh.alignment == verified.alignment
                && kv_maps_eq_exact(&sh.kv, &verified.kv)
                && sh.tensors.len() == verified.tensors.len(),
            "source shard {} version, descriptors, or metadata do not match pinned on-disk header",
            sh.path.display()
        );
        for (caller_t, live_t) in sh.tensors.iter().zip(&verified.tensors) {
            if caller_t.shard_path != sh.path {
                let entry_id = file_identity(&caller_t.shard_path).with_context(|| {
                    format!(
                        "tensor {:?} references inaccessible shard_path {}",
                        caller_t.name,
                        caller_t.shard_path.display()
                    )
                })?;
                ensure!(
                    entry_id == handle_id,
                    "tensor {:?} shard_path {} does not match owning shard {}",
                    caller_t.name,
                    caller_t.shard_path.display(),
                    sh.path.display()
                );
            }
            ensure!(
                caller_t.name == live_t.name
                    && caller_t.dims == live_t.dims
                    && caller_t.ggml_type == live_t.ggml_type
                    && caller_t.offset_in_data == live_t.offset_in_data
                    && caller_t.byte_len == live_t.byte_len
                    && caller_t.file_data_base == live_t.file_data_base,
                "tensor {:?} descriptor does not match pinned shard {} layout",
                caller_t.name,
                sh.path.display()
            );
        }

        protected_paths.push(sh.path.clone());
        source_files.push(file);
        verified_shards.push(verified);
    }

    validate_split_metadata(&verified_shards)?;
    let geom = resolve_model_geometry(&verified_shards)?;
    ensure!(
        end_layer <= geom.physical_layers,
        "end_layer {end_layer} exceeds model physical n_layers {}",
        geom.physical_layers
    );
    if role == SliceRole::HeadEmbed {
        ensure!(
            end_layer < geom.physical_layers,
            "SliceRole::HeadEmbed requires end_layer ({end_layer}) < physical_layers ({})",
            geom.physical_layers
        );
    }
    if role == SliceRole::Tail {
        ensure!(
            end_layer == geom.physical_layers,
            "SliceRole::Tail requires end_layer ({end_layer}) == physical_layers ({})",
            geom.physical_layers
        );
    }
    let tail_needs_embed = if role == SliceRole::Tail {
        shards_tail_needs_embed(&geom, &verified_shards)?
    } else {
        false
    };
    let alignment = validate_alignment(verified_shards[0].alignment)?;

    ensure!(
        !is_multi_shard_filename(out_path)?,
        "output path {} uses a multi-shard split filename; standalone stage slices must use a single-file basename",
        out_path.display()
    );
    ensure_output_does_not_alias_sources(out_path, &protected_paths)?;
    if !opts.overwrite {
        match std::fs::symlink_metadata(out_path) {
            Ok(_) => bail!(
                "refusing to overwrite existing output {} (pass overwrite=true to replace)",
                out_path.display()
            ),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(e).with_context(|| {
                    format!(
                        "failed to check existing destination {} before slicing",
                        out_path.display()
                    )
                });
            }
        }
    }

    // Carry the shared `HeaderBudget` across global dedup, selection, completeness, and KV planning!
    let mut global_names: BTreeSet<&str> = BTreeSet::new();
    let mut selected: Vec<(usize, &TensorEntry)> = Vec::new();
    for (sh_idx, sh) in verified_shards.iter().enumerate() {
        for t in &sh.tensors {
            budget.charge_transient(48)?;
            ensure!(
                global_names.insert(t.name.as_str()),
                "duplicate tensor name {:?} across input shards",
                t.name
            );
            let keep = match geom.classify_tensor(&t.name)? {
                TensorRoleClass::TrunkLayer(il) => (first_layer..end_layer).contains(&il),
                TensorRoleClass::Dictionary => matches!(role, SliceRole::Head | SliceRole::HeadEmbed),
                TensorRoleClass::HeadEmbed => {
                    matches!(role, SliceRole::Head | SliceRole::HeadEmbed)
                        || (role == SliceRole::Tail && tail_needs_embed)
                }
                TensorRoleClass::MtpBlock(_)
                | TensorRoleClass::MtpGlobal
                | TensorRoleClass::OutputHead => matches!(role, SliceRole::Head | SliceRole::Tail),
            };
            if keep {
                budget.charge_transient(u64::try_from(std::mem::size_of::<(usize, &TensorEntry)>())?)?;
                selected.try_reserve(1).context("failed growing selected tensor list")?;
                selected.push((sh_idx, t));
            }
        }
    }
    ensure!(
        !selected.is_empty(),
        "no tensors matched layer range {first_layer}..{end_layer} (role={role:?})"
    );
    let scope = match role {
        SliceRole::Head => ValidationScope::HeadSlice {
            end_layer,
            include_output: true,
        },
        SliceRole::HeadEmbed => ValidationScope::HeadSlice {
            end_layer,
            include_output: false,
        },
        SliceRole::Stage => ValidationScope::StageSlice {
            first_layer,
            end_layer,
        },
        SliceRole::Tail => ValidationScope::TailSlice {
            first_layer,
            end_layer,
            require_embed: tail_needs_embed,
        },
    };
    validate_role_completeness(
        &geom,
        &verified_shards[0].kv,
        selected.iter().map(|&(_, t)| t),
        scope,
        &mut budget,
    )?;

    let align_val = MetadataValue::U32(u32::try_from(alignment).context("alignment exceeds u32")?);
    let first_val =
        MetadataValue::U32(u32::try_from(first_layer).context("first_layer exceeds u32")?);
    let end_val = MetadataValue::U32(u32::try_from(end_layer).context("end_layer exceeds u32")?);
    let total_val = MetadataValue::U32(
        u32::try_from(geom.physical_layers).context("physical_layers exceeds u32")?,
    );

    let no_vocab_val = MetadataValue::Str("no_vocab".to_string());
    let mut kv_refs: BTreeMap<&str, &MetadataValue> = BTreeMap::new();
    for (k, v) in &verified_shards[0].kv {
        if k.starts_with("split.") {
            continue;
        }
        if role == SliceRole::Stage && k.starts_with("tokenizer.") {
            continue;
        }
        validate_gguf_key(k)?;
        budget.charge_transient(48)?;
        kv_refs.insert(k.as_str(), v);
    }
    if role == SliceRole::Stage {
        kv_refs.insert("tokenizer.ggml.model", &no_vocab_val);
    }
    kv_refs.insert("general.alignment", &align_val);
    kv_refs.insert("accord.stage.first_layer", &first_val);
    kv_refs.insert("accord.stage.end_layer", &end_val);
    kv_refs.insert("accord.stage.total_layers", &total_val);

    ensure!(
        u64::try_from(kv_refs.len()).unwrap_or(u64::MAX) <= MAX_KV_COUNT,
        "output KV count {} exceeds MAX_KV_COUNT ({MAX_KV_COUNT})",
        kv_refs.len()
    );
    ensure!(
        u64::try_from(selected.len()).unwrap_or(u64::MAX) <= MAX_TENSOR_COUNT,
        "output tensor count {} exceeds MAX_TENSOR_COUNT ({MAX_TENSOR_COUNT})",
        selected.len()
    );
    validate_output_header_limits(&kv_refs, &selected, alignment, out_path, max_header_bytes)?;

    let offset_bytes = u64::try_from(selected.len())?.checked_mul(8).context("offset budget ovf")?;
    budget.charge_transient(offset_bytes)?;
    let mut planned_offsets = Vec::new();
    planned_offsets
        .try_reserve_exact(selected.len())
        .context("failed to reserve output tensor offset table")?;
    let mut cur_data_off = 0u64;
    for &(_, t) in &selected {
        planned_offsets.push(cur_data_off);
        let padded_len = align_up(t.byte_len, alignment)?;
        cur_data_off = cur_data_off
            .checked_add(padded_len)
            .context("output GGUF tensor data size overflow")?;
    }
    let total_data_bytes = cur_data_off;

    let mut staged = create_exclusive_part_file(out_path)?;
    let (bytes_written, streamed_sha256) = write_stage_payload(
        staged.file_mut()?,
        &mut source_files,
        &kv_refs,
        &selected,
        &planned_offsets,
        alignment,
        total_data_bytes,
    )?;

    {
        let expected_part_id = staged.part_identity();
        let pinned_file = staged.file_mut()?;
        let handle_len = pinned_file
            .metadata()
            .context("failed to stat pinned staged GGUF handle")?
            .len();
        ensure!(
            handle_len == bytes_written,
            "staged part size mismatch on handle: expected {bytes_written}, got {handle_len}"
        );
        ensure!(
            file_identity_handle(pinned_file)? == expected_part_id,
            "staged part file handle identity changed before verification"
        );
        if opts.verify_output_sha256 {
            pinned_file
                .seek(SeekFrom::Start(0))
                .context("failed seeking pinned staged part for SHA-256 verification")?;
            let (verified_len, disk_sha256) = compute_reader_size_and_sha256(pinned_file)?;
            ensure!(
                verified_len == bytes_written,
                "verified part byte count mismatch: expected {bytes_written}, read {verified_len}"
            );
            ensure!(
                disk_sha256 == streamed_sha256,
                "staged part SHA-256 verification mismatch before publish"
            );
        }
    }

    ensure!(
        !is_multi_shard_filename(out_path)?,
        "output path {} uses a multi-shard split filename; standalone stage slices must use a single-file basename",
        out_path.display()
    );
    ensure_output_does_not_alias_sources(out_path, &protected_paths)?;
    #[cfg(test)]
    publish_staged_part(&mut staged, out_path, opts.overwrite, hooks)?;
    #[cfg(not(test))]
    publish_staged_part(&mut staged, out_path, opts.overwrite)?;

    Ok(SliceStats {
        tensors_written: selected.len(),
        bytes_written,
        total_bytes_written: bytes_written,
        output_sha256: streamed_sha256,
    })
}

fn validate_output_header_limits(
    kv_refs: &BTreeMap<&str, &MetadataValue>,
    selected: &[(usize, &TensorEntry)],
    alignment: u64,
    out_path: &Path,
    limit: u64,
) -> Result<()> {
    let mut serialized = 24u64;
    for (&k, &v) in kv_refs {
        let klen = u64::try_from(k.len()).context("kv key length exceeds u64")?;
        let vlen = v.serialized_byte_len()?;
        serialized = serialized
            .checked_add(8)
            .and_then(|b| b.checked_add(klen))
            .and_then(|b| b.checked_add(vlen))
            .context("output header size overflow")?;
    }
    for &(_, t) in selected {
        let nlen = u64::try_from(t.name.len()).context("tensor name length exceeds u64")?;
        let dlen = u64::try_from(t.dims.len())
            .context("tensor ndim exceeds u64")?
            .checked_mul(8)
            .context("tensor dims byte len overflow")?;
        serialized = serialized
            .checked_add(8)
            .and_then(|b| b.checked_add(nlen))
            .and_then(|b| b.checked_add(4))
            .and_then(|b| b.checked_add(dlen))
            .and_then(|b| b.checked_add(12))
            .context("output header size overflow")?;
    }
    let aligned = align_up(serialized, alignment)?;
    ensure!(
        aligned <= limit,
        "output GGUF serialized header ({aligned} B) exceeds header budget ({limit} B)"
    );

    let mut total_data_bytes = 0u64;
    for &(_, t) in selected {
        let padded = align_up(t.byte_len, alignment)?;
        total_data_bytes = total_data_bytes
            .checked_add(padded)
            .context("output tensor data size overflow")?;
    }
    let out_file_len = aligned
        .checked_add(total_data_bytes)
        .context("output GGUF total file size overflow")?;
    let sel_refs: Vec<&TensorEntry> = selected.iter().map(|&(_, t)| t).collect();
    simulate_reader_header_peak_bytes(kv_refs, &sel_refs, out_path, out_file_len, limit)?;
    Ok(())
}

fn write_stage_payload(
    part_file: &mut File,
    source_files: &mut [File],
    kv_refs: &BTreeMap<&str, &MetadataValue>,
    selected: &[(usize, &TensorEntry)],
    planned_offsets: &[u64],
    alignment: u64,
    total_data_bytes: u64,
) -> Result<(u64, [u8; 32])> {
    let mut w = HashingCountWriter::new(BufWriter::with_capacity(4 * 1024 * 1024, part_file));

    w.write_all(GGUF_MAGIC)?;
    w.write_u32(3)?;
    w.write_u64(u64::try_from(selected.len()).context("selected tensor count exceeds u64")?)?;
    w.write_u64(u64::try_from(kv_refs.len()).context("kv count exceeds u64")?)?;

    for (&k, &v) in kv_refs {
        w.write_string(k)?;
        write_metadata_val(&mut w, v)?;
    }
    for (&(_, t), &off) in selected.iter().zip(planned_offsets) {
        w.write_string(&t.name)?;
        w.write_u32(u32::try_from(t.dims.len()).context("tensor ndim exceeds u32")?)?;
        for &d in &t.dims {
            w.write_u64(d)?;
        }
        w.write_u32(t.ggml_type)?;
        w.write_u64(off)?;
    }
    w.pad_to(alignment)?;
    let out_data_base = w.pos;

    let mut buf = vec![0u8; COPY_CHUNK];
    for (&(sh_idx, t), &off) in selected.iter().zip(planned_offsets) {
        let target_pos = out_data_base
            .checked_add(off)
            .context("output tensor position overflow")?;
        ensure!(
            w.pos == target_pos,
            "internal slicer offset invariant violated for {:?}: pos={} != expected={target_pos}",
            t.name,
            w.pos
        );

        let src_file = &mut source_files[sh_idx];
        let src_start = t
            .file_data_base
            .checked_add(t.offset_in_data)
            .context("source tensor seek position overflow")?;
        src_file.seek(SeekFrom::Start(src_start))?;

        let mut rem = t.byte_len;
        while rem > 0 {
            let step_u64 = rem.min(buf.len() as u64);
            let step = usize::try_from(step_u64).context("copy chunk exceeds usize")?;
            src_file.read_exact(&mut buf[..step])?;
            w.write_all(&buf[..step])?;
            rem -= step_u64;
        }

        let padded_len = align_up(t.byte_len, alignment)?;
        let pad_bytes = padded_len - t.byte_len;
        if pad_bytes > 0 {
            w.write_zeros(pad_bytes)?;
        }
    }

    let expected_end = out_data_base
        .checked_add(total_data_bytes)
        .context("output GGUF total size overflow")?;
    ensure!(
        w.pos == expected_end,
        "output GGUF end position {} != expected {expected_end}",
        w.pos
    );

    let (buf_writer, total_bytes, sha256) = w.finish()?;
    let file = buf_writer
        .into_inner()
        .map_err(|e| anyhow::anyhow!("failed flushing staged GGUF buffer: {}", e.error()))?;
    file.sync_all().context("failed to fsync staged GGUF part file")?;
    Ok((total_bytes, sha256))
}

fn write_metadata_val<W: Write>(w: &mut HashingCountWriter<W>, val: &MetadataValue) -> Result<()> {
    match val {
        MetadataValue::U8(v) => {
            w.write_u32(0)?;
            w.write_all(&[*v])?;
        }
        MetadataValue::I8(v) => {
            w.write_u32(1)?;
            w.write_all(&[*v as u8])?;
        }
        MetadataValue::U16(v) => {
            w.write_u32(2)?;
            w.write_all(&v.to_le_bytes())?;
        }
        MetadataValue::I16(v) => {
            w.write_u32(3)?;
            w.write_all(&v.to_le_bytes())?;
        }
        MetadataValue::U32(v) => {
            w.write_u32(4)?;
            w.write_u32(*v)?;
        }
        MetadataValue::I32(v) => {
            w.write_u32(5)?;
            w.write_u32(*v as u32)?;
        }
        MetadataValue::F32(v) => {
            w.write_u32(6)?;
            w.write_u32(v.to_bits())?;
        }
        MetadataValue::Bool(v) => {
            w.write_u32(7)?;
            w.write_all(&[u8::from(*v)])?;
        }
        MetadataValue::Str(s) => {
            w.write_u32(8)?;
            w.write_string(s)?;
        }
        MetadataValue::U64(v) => {
            w.write_u32(10)?;
            w.write_u64(*v)?;
        }
        MetadataValue::I64(v) => {
            w.write_u32(11)?;
            w.write_u64(*v as u64)?;
        }
        MetadataValue::F64(v) => {
            w.write_u32(12)?;
            w.write_u64(v.to_bits())?;
        }
        MetadataValue::Array {
            elem_type,
            raw_bytes,
            len,
        } => {
            w.write_u32(9)?;
            w.write_u32(*elem_type)?;
            w.write_u64(*len)?;
            w.write_all(raw_bytes)?;
        }
    }
    Ok(())
}

struct HashingCountWriter<W> {
    inner: W,
    pos: u64,
    hasher: Sha256Hasher,
}

impl<W: Write> HashingCountWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            pos: 0,
            hasher: Sha256Hasher::new(),
        }
    }

    fn write_all(&mut self, buf: &[u8]) -> Result<()> {
        self.inner.write_all(buf)?;
        self.hasher.update(buf);
        let len_u64 = u64::try_from(buf.len()).context("write slice length exceeds u64")?;
        self.pos = self.pos.checked_add(len_u64).context("output GGUF byte count overflow")?;
        Ok(())
    }

    fn write_u32(&mut self, v: u32) -> Result<()> {
        self.write_all(&v.to_le_bytes())
    }

    fn write_u64(&mut self, v: u64) -> Result<()> {
        self.write_all(&v.to_le_bytes())
    }

    fn write_string(&mut self, s: &str) -> Result<()> {
        let len_u64 = u64::try_from(s.len()).context("string length exceeds u64")?;
        self.write_u64(len_u64)?;
        self.write_all(s.as_bytes())
    }

    fn write_zeros(&mut self, mut n: u64) -> Result<()> {
        const ZEROS: [u8; 4096] = [0u8; 4096];
        while n > 0 {
            let step = usize::try_from(n.min(ZEROS.len() as u64)).unwrap_or(ZEROS.len());
            self.write_all(&ZEROS[..step])?;
            n -= step as u64;
        }
        Ok(())
    }

    fn pad_to(&mut self, align: u64) -> Result<()> {
        let next = align_up(self.pos, align)?;
        self.write_zeros(next - self.pos)
    }

    fn finish(mut self) -> Result<(W, u64, [u8; 32])> {
        self.inner.flush()?;
        Ok((self.inner, self.pos, self.hasher.finalize()))
    }
}
