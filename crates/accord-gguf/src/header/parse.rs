//! Constant-RAM GGUF v2/v3 shard header parser and exact reader peak-memory simulator.
//!
//! - **Inputs**: Open GGUF shard file handles (or paths) and a shared [`HeaderBudget`], plus
//!   serialized KV/tensor slices for peak-budget simulation.
//! - **Outputs**: Validated [`ParsedShard`] headers without loading tensor payloads, and exact
//!   simulated peak byte counts for sliced output verification.
//! - **Invariants**: Enforces the 128 MiB peak+live header budget, rejects duplicate keys or
//!   tensor names, and requires strict sequential descriptor-order offset continuity.

use super::{
    DEFAULT_ALIGNMENT, GGUF_MAGIC, MAX_HEADER_BYTES, MAX_KV_COUNT, MAX_TENSOR_COUNT,
    MAX_TENSOR_DIMS, MetadataValue, ParsedShard, TensorEntry, align_up, tensor_byte_size,
    validate_alignment,
};
use crate::reader::{CountReader, HeaderBudget, next_string_array_cap};
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

const READER_BUF_BYTES: usize = 128 * 1024;
const SMALL_FILE_READER_BUF_BYTES: usize = 8 * 1024;

/// Parses and validates a single GGUF v2/v3 shard header without loading tensor payloads.
pub fn parse_shard_header(path: &Path) -> Result<ParsedShard> {
    let mut f = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut budget = HeaderBudget::new(MAX_HEADER_BYTES);
    parse_shard_header_from_file_with_budget(&mut f, path, &mut budget)
}

#[cfg(test)]
pub(crate) fn parse_shard_header_with_budget_stats(
    file: &mut File,
    path: &Path,
    limit: u64,
) -> Result<(ParsedShard, u64, u64)> {
    let mut budget = HeaderBudget::new(limit);
    let shard = parse_shard_header_from_file_with_budget(file, path, &mut budget)?;
    Ok((shard, budget.retained, budget.peak))
}

/// Parses and validates a GGUF v2/v3 shard header from an already-open file handle under a
/// shared [`HeaderBudget`] carried across shards, geometry, validation, and slicing.
pub(crate) fn parse_shard_header_from_file_with_budget(
    file: &mut File,
    path: &Path,
    budget: &mut HeaderBudget,
) -> Result<ParsedShard> {
    let file_len = file
        .metadata()
        .with_context(|| format!("failed to stat {}", path.display()))?
        .len();

    let buf_cap = reader_buf_cap_for_file_len(file_len);
    budget.charge_transient(buf_cap as u64)?;
    let mut r = CountReader::new(BufReader::with_capacity(buf_cap, file), file_len, budget);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    ensure!(&magic == GGUF_MAGIC, "{}: not a GGUF file", path.display());
    let version = r.read_u32()?;
    ensure!(
        version == 2 || version == 3,
        "{}: unsupported GGUF version {version}",
        path.display()
    );
    let n_tensors = r.read_u64()?;
    let n_kv = r.read_u64()?;
    ensure!(
        n_tensors <= MAX_TENSOR_COUNT,
        "{}: tensor count {n_tensors} exceeds limit {MAX_TENSOR_COUNT}",
        path.display()
    );
    ensure!(
        n_kv <= MAX_KV_COUNT,
        "{}: metadata key count {n_kv} exceeds limit {MAX_KV_COUNT}",
        path.display()
    );
    let min_kv_bytes = n_kv.checked_mul(14).context("KV table size overflow")?;
    ensure!(
        r.pos
            .checked_add(min_kv_bytes)
            .is_some_and(|end| end <= file_len),
        "{}: declared n_kv={n_kv} exceeds remaining file bytes",
        path.display()
    );

    let mut kv = BTreeMap::new();
    for _ in 0..n_kv {
        let key = r.read_and_validate_key(path)?;
        ensure!(
            !kv.contains_key(&key),
            "{}: duplicate GGUF metadata key {key:?}",
            path.display()
        );
        let vtype = r.read_u32()?;
        let val = r.read_val(vtype)?;
        kv.insert(key, val);
    }

    let alignment = match kv.get("general.alignment") {
        Some(MetadataValue::U32(raw)) => validate_alignment(*raw as u64)
            .with_context(|| format!("{}: invalid general.alignment", path.display()))?,
        Some(_) => bail!(
            "{}: general.alignment must be GGUF_TYPE_UINT32 (type 4)",
            path.display()
        ),
        None => DEFAULT_ALIGNMENT,
    };

    let min_tensor_bytes = n_tensors
        .checked_mul(33)
        .context("tensor table size overflow")?;
    ensure!(
        r.pos
            .checked_add(min_tensor_bytes)
            .is_some_and(|end| end <= file_len),
        "{}: declared n_tensors={n_tensors} exceeds remaining file bytes",
        path.display()
    );

    let n_tensors_usize = usize::try_from(n_tensors).context("tensor count exceeds usize")?;
    let shard_path_bytes = u64::try_from(path.as_os_str().len())
        .context("shard path length exceeds u64")?
        .checked_add(32)
        .context("shard path budget overflow")?;
    let entry_slot_bytes = u64::try_from(std::mem::size_of::<TensorEntry>())
        .context("TensorEntry size exceeds u64")?;
    // Conservative per-entry BTreeSet node overhead (no whole-table 2x hashbrown rehash!).
    let btree_dedup_entry_bytes = u64::try_from(std::mem::size_of::<String>())
        .context("String size exceeds u64")?
        .checked_add(96)
        .context("BTreeSet node overhead overflow")?;

    let mut tensors: Vec<TensorEntry> = Vec::new();
    let mut seen_names: BTreeSet<String> = BTreeSet::new();

    let mut expected_offset = 0u64;
    for _ in 0..n_tensors_usize {
        if tensors.len() == tensors.capacity() {
            let old_cap = tensors.capacity();
            let target_cap = next_tensor_table_cap(old_cap, n_tensors_usize);
            let old_bytes = u64::try_from(old_cap)
                .context("cap overflow")?
                .checked_mul(entry_slot_bytes)
                .context("tensor table byte size overflow")?;
            let new_bytes = u64::try_from(target_cap)
                .context("cap overflow")?
                .checked_mul(entry_slot_bytes)
                .context("tensor table byte size overflow")?;
            r.budget.check_peak_add(new_bytes)?;
            tensors
                .try_reserve_exact(target_cap - tensors.len())
                .context("failed to reserve tensor descriptor table")?;
            let actual_bytes = u64::try_from(tensors.capacity())
                .context("cap overflow")?
                .checked_mul(entry_slot_bytes)
                .context("tensor table byte size overflow")?;
            r.budget.adjust_retained(old_bytes, actual_bytes)?;
        }

        let name = r.read_and_validate_tensor_name(path)?;
        let name_cap = u64::try_from(name.capacity()).context("name cap overflow")?;
        let dedup_charge = btree_dedup_entry_bytes
            .checked_add(name_cap)
            .context("dedup entry budget overflow")?;
        r.budget.charge_transient(dedup_charge)?;
        ensure!(
            seen_names.insert(name.clone()),
            "{}: duplicate tensor name {name:?}",
            path.display()
        );

        let ndim_u32 = r.read_u32()?;
        let ndim = usize::try_from(ndim_u32).context("tensor ndim exceeds usize")?;
        ensure!(
            (1..=MAX_TENSOR_DIMS).contains(&ndim),
            "{}: tensor {name:?} has invalid ndim {ndim} (expected 1..={MAX_TENSOR_DIMS})",
            path.display()
        );
        let dims_bytes = u64::try_from(ndim)
            .context("ndim exceeds u64")?
            .checked_mul(8)
            .context("dims budget overflow")?;
        r.budget.charge_retained(dims_bytes)?;
        r.budget.charge_retained(shard_path_bytes)?;
        let mut dims = Vec::new();
        dims.try_reserve_exact(ndim)
            .context("failed to reserve tensor dims")?;
        for _ in 0..ndim {
            dims.push(r.read_u64()?);
        }

        let ggml_type = r.read_u32()?;
        let offset_in_data = r.read_u64()?;
        let byte_len =
            tensor_byte_size(&dims, ggml_type).with_context(|| format!("tensor {name:?}"))?;

        ensure!(
            offset_in_data == expected_offset,
            "{}: tensor {name:?} offset {offset_in_data} != expected contiguous offset {expected_offset}",
            path.display()
        );
        let padded_len = align_up(byte_len, alignment)?;
        expected_offset = expected_offset
            .checked_add(padded_len)
            .with_context(|| format!("tensor {name:?} cumulative data size overflow"))?;

        tensors.push(TensorEntry {
            name,
            dims,
            ggml_type,
            offset_in_data,
            byte_len,
            shard_path: path.to_path_buf(),
            file_data_base: 0,
        });
    }

    let data_base = if tensors.is_empty() {
        // Metadata-only split shards (`n_tensors == 0`, e.g. llama-gguf-split shard 1) contain
        // no tensor data section and legally omit trailing alignment padding.
        r.pos
    } else {
        let aligned = align_up(r.pos, alignment)?;
        ensure!(
            aligned <= file_len,
            "{}: header data_base ({aligned}) exceeds file length ({file_len})",
            path.display()
        );
        aligned
    };

    for t in &mut tensors {
        t.file_data_base = data_base;
        let abs_start = data_base
            .checked_add(t.offset_in_data)
            .with_context(|| format!("tensor {:?} start offset overflow", t.name))?;
        let abs_end = abs_start
            .checked_add(t.byte_len)
            .with_context(|| format!("tensor {:?} end offset overflow", t.name))?;
        ensure!(
            abs_end <= file_len,
            "{}: tensor {:?} data [{abs_start}..{abs_end}] exceeds file length {file_len}",
            path.display(),
            t.name
        );
    }

    drop(seen_names);
    drop(r);
    budget.release_transient_to_retained();

    Ok(ParsedShard {
        path: path.to_path_buf(),
        version,
        alignment,
        data_base,
        file_len,
        kv,
        tensors,
    })
}

/// Simulates the EXACT reader [`HeaderBudget`] transitions in sorted serialization order
/// (including key scratch growth, string-array reallocation peaks, and tensor descriptor table
/// growth) to guarantee the output header can never fail the reader's `limit`!
pub(crate) fn simulate_reader_header_peak_bytes(
    kv_refs: &BTreeMap<&str, &MetadataValue>,
    selected: &[&TensorEntry],
    out_path: &Path,
    out_file_len: u64,
    limit: u64,
) -> Result<u64> {
    let mut sim = HeaderBudget::new(limit);
    sim.charge_transient(reader_buf_cap_for_file_len(out_file_len) as u64)?;
    let mut scratch_cap: u64 = 0;

    for (&k, &v) in kv_refs {
        let klen = u64::try_from(k.len()).context("key len exceeds u64")?;
        if klen > scratch_cap {
            sim.check_peak_add(klen)?;
            sim.adjust_transient(scratch_cap, klen)?;
            scratch_cap = klen;
        }
        sim.charge_retained(klen.checked_add(96).context("key budget overflow")?)?;
        match v {
            MetadataValue::Str(s) => {
                let slen = u64::try_from(s.len()).context("str len exceeds u64")?;
                sim.charge_retained(slen.checked_add(32).context("str budget overflow")?)?;
            }
            MetadataValue::Array {
                elem_type: 8,
                raw_bytes,
                len,
            } => {
                simulate_string_array_growth(&mut sim, raw_bytes, *len)?;
            }
            MetadataValue::Array { raw_bytes, .. } => {
                let rlen = u64::try_from(raw_bytes.len()).context("array len exceeds u64")?;
                sim.charge_retained(rlen)?;
            }
            _ => {}
        }
    }

    let entry_slot_bytes = u64::try_from(std::mem::size_of::<TensorEntry>())
        .context("TensorEntry size exceeds u64")?;
    let btree_dedup_entry_bytes = u64::try_from(std::mem::size_of::<String>())
        .context("String size exceeds u64")?
        .checked_add(96)
        .context("BTreeSet overhead overflow")?;
    let path_bytes = u64::try_from(out_path.as_os_str().len())
        .context("out_path len exceeds u64")?
        .checked_add(32)
        .context("out_path budget overflow")?;

    let n_tensors = selected.len();
    let mut cur_cap = 0usize;
    for (idx, t) in selected.iter().enumerate() {
        if idx == cur_cap {
            let target_cap = next_tensor_table_cap(cur_cap, n_tensors);
            let old_bytes = u64::try_from(cur_cap)?.checked_mul(entry_slot_bytes).context("ovf")?;
            let new_bytes = u64::try_from(target_cap)?.checked_mul(entry_slot_bytes).context("ovf")?;
            sim.check_peak_add(new_bytes)?;
            sim.adjust_retained(old_bytes, new_bytes)?;
            cur_cap = target_cap;
        }
        let nlen = u64::try_from(t.name.len()).context("name len exceeds u64")?;
        sim.charge_retained(nlen)?;
        sim.charge_transient(btree_dedup_entry_bytes.checked_add(nlen).context("dedup ovf")?)?;
        let dlen = u64::try_from(t.dims.len())?.checked_mul(8).context("dims ovf")?;
        sim.charge_retained(dlen)?;
        sim.charge_retained(path_bytes)?;
    }
    Ok(sim.peak)
}

fn simulate_string_array_growth(sim: &mut HeaderBudget, raw_bytes: &[u8], len: u64) -> Result<()> {
    let mut pos = 0usize;
    let mut out_len = 0usize;
    let mut out_cap = 0usize;
    let prefix_bytes = len
        .checked_mul(8)
        .context("string array length prefix overflow")?;
    if prefix_bytes > 0 {
        let init_cap = usize::try_from(prefix_bytes)
            .context("string array initial cap exceeds usize")?;
        if sim.check_peak_add(prefix_bytes).is_ok() {
            sim.adjust_retained(0, prefix_bytes)?;
            out_cap = init_cap;
        }
    }
    for _ in 0..len {
        ensure!(
            pos + 8 <= raw_bytes.len(),
            "malformed string array raw_bytes: truncated length prefix"
        );
        let slen_u64 = u64::from_le_bytes(raw_bytes[pos..pos + 8].try_into().unwrap());
        let slen = usize::try_from(slen_u64).context("string array elem len exceeds usize")?;
        pos += 8;
        ensure!(
            pos.checked_add(slen).is_some_and(|e| e <= raw_bytes.len()),
            "malformed string array raw_bytes: truncated string payload"
        );
        pos += slen;

        let needed = out_len
            .checked_add(8)
            .and_then(|v| v.checked_add(slen))
            .context("string array total len overflow")?;
        if needed > out_cap {
            let old_cap = out_cap as u64;
            let step_cap = next_string_array_cap(out_cap, needed);
            let target_u64 = u64::try_from(step_cap).context("target cap exceeds u64")?;
            let chosen = if sim.check_peak_add(target_u64).is_err() {
                let needed_u64 = u64::try_from(needed).context("needed exceeds u64")?;
                sim.check_peak_add(needed_u64)?;
                needed
            } else {
                step_cap
            };
            sim.adjust_retained(old_cap, chosen as u64)?;
            out_cap = chosen;
        }
        out_len = needed;
    }
    ensure!(
        pos == raw_bytes.len(),
        "malformed string array raw_bytes: trailing unparsed bytes"
    );
    Ok(())
}

fn reader_buf_cap_for_file_len(file_len: u64) -> usize {
    if file_len >= READER_BUF_BYTES as u64 {
        READER_BUF_BYTES
    } else {
        SMALL_FILE_READER_BUF_BYTES
    }
}

fn next_tensor_table_cap(old_cap: usize, total: usize) -> usize {
    let step = old_cap.clamp(64, 1024);
    old_cap.saturating_add(step).min(total)
}
