//! Budgeted GGUF binary header reader (`HeaderBudget` + `CountReader`) with peak+live
//! allocation accounting and scratch-buffer validation before heap retention.

use crate::header::{
    MAX_ARRAY_LEN, MAX_KEY_BYTES, MAX_TENSOR_NAME_BYTES, MetadataValue, validate_gguf_key,
    validate_tensor_name,
};
use anyhow::{Context, Result, bail, ensure};
use std::io::Read;
use std::path::Path;

pub(crate) struct HeaderBudget {
    pub live: u64,
    pub retained: u64,
    pub peak: u64,
    pub limit: u64,
}

impl HeaderBudget {
    pub fn new(limit: u64) -> Self {
        Self {
            live: 0,
            retained: 0,
            peak: 0,
            limit,
        }
    }

    pub fn check_peak_add(&mut self, extra_peak: u64) -> Result<()> {
        let candidate = self
            .live
            .checked_add(extra_peak)
            .context("GGUF header memory budget overflow")?;
        ensure!(
            candidate <= self.limit,
            "GGUF header memory budget exceeded ({candidate} > {} bytes)",
            self.limit
        );
        if candidate > self.peak {
            self.peak = candidate;
        }
        Ok(())
    }

    pub fn charge_retained(&mut self, bytes: u64) -> Result<()> {
        self.check_peak_add(bytes)?;
        self.live += bytes;
        self.retained = self
            .retained
            .checked_add(bytes)
            .context("GGUF header retained memory overflow")?;
        Ok(())
    }

    pub fn charge_transient(&mut self, bytes: u64) -> Result<()> {
        self.check_peak_add(bytes)?;
        self.live += bytes;
        Ok(())
    }

    pub fn adjust_retained(&mut self, old_bytes: u64, new_bytes: u64) -> Result<()> {
        let live_after = self
            .live
            .saturating_sub(old_bytes)
            .checked_add(new_bytes)
            .context("GGUF header live budget overflow")?;
        ensure!(
            live_after <= self.limit,
            "GGUF header memory budget exceeded ({live_after} > {} bytes)",
            self.limit
        );
        if live_after > self.peak {
            self.peak = live_after;
        }
        self.live = live_after;
        self.retained = self
            .retained
            .saturating_sub(old_bytes)
            .checked_add(new_bytes)
            .context("GGUF header retained budget overflow")?;
        Ok(())
    }

    pub fn adjust_transient(&mut self, old_bytes: u64, new_bytes: u64) -> Result<()> {
        let live_after = self
            .live
            .saturating_sub(old_bytes)
            .checked_add(new_bytes)
            .context("GGUF header live budget overflow")?;
        ensure!(
            live_after <= self.limit,
            "GGUF header memory budget exceeded ({live_after} > {} bytes)",
            self.limit
        );
        if live_after > self.peak {
            self.peak = live_after;
        }
        self.live = live_after;
        Ok(())
    }

    pub fn release_transient_to_retained(&mut self) {
        self.live = self.retained;
    }
}

pub(crate) struct CountReader<'b, R> {
    inner: R,
    pub pos: u64,
    file_len: u64,
    pub budget: &'b mut HeaderBudget,
    key_scratch: Vec<u8>,
}

impl<'b, R: Read> CountReader<'b, R> {
    pub fn new(inner: R, file_len: u64, budget: &'b mut HeaderBudget) -> Self {
        Self {
            inner,
            pos: 0,
            file_len,
            budget,
            key_scratch: Vec::new(),
        }
    }

    pub fn read_exact(&mut self, buf: &mut [u8]) -> Result<()> {
        let len_u64 = u64::try_from(buf.len()).context("read buffer length exceeds u64")?;
        let next_pos = self.pos.checked_add(len_u64).context("GGUF header offset overflow")?;
        ensure!(
            next_pos <= self.file_len,
            "unexpected EOF in GGUF header (need byte {next_pos}, file_len={})",
            self.file_len
        );
        self.inner.read_exact(buf)?;
        self.pos = next_pos;
        Ok(())
    }

    pub fn read_u32(&mut self) -> Result<u32> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    pub fn read_u64(&mut self) -> Result<u64> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    /// Reads a metadata key into budgeted scratch, validates UTF-8, embedded NULs, and GGUF key
    /// grammar BEFORE allocating the retained `String`.
    pub fn read_and_validate_key(&mut self, path: &Path) -> Result<String> {
        let len_u64 = self.read_u64()?;
        ensure!(
            len_u64 >= 1 && len_u64 <= MAX_KEY_BYTES as u64,
            "{}: GGUF metadata key length {len_u64} outside 1..={MAX_KEY_BYTES}",
            path.display()
        );
        ensure!(
            self.pos
                .checked_add(len_u64)
                .is_some_and(|end| end <= self.file_len),
            "{}: GGUF metadata key length {len_u64} exceeds remaining file bytes",
            path.display()
        );
        let len = usize::try_from(len_u64).context("GGUF key length exceeds usize")?;
        if self.key_scratch.capacity() < len {
            let old_cap = self.key_scratch.capacity() as u64;
            let new_cap = len as u64;
            self.budget.check_peak_add(new_cap)?;
            self.key_scratch
                .try_reserve_exact(len - self.key_scratch.len())
                .context("failed to reserve key scratch buffer")?;
            let actual_cap = self.key_scratch.capacity() as u64;
            self.budget.adjust_transient(old_cap, actual_cap)?;
        }
        self.key_scratch.resize(len, 0);
        let mut tmp = std::mem::take(&mut self.key_scratch);
        let read_res = self.read_exact(&mut tmp[..len]);
        self.key_scratch = tmp;
        read_res?;

        let slice = &self.key_scratch[..len];
        ensure!(
            !slice.contains(&0),
            "{}: GGUF metadata key contains embedded NUL byte",
            path.display()
        );
        let key_str = std::str::from_utf8(slice).with_context(|| {
            format!("{}: GGUF metadata key contains invalid UTF-8", path.display())
        })?;
        validate_gguf_key(key_str)
            .with_context(|| format!("{}: invalid GGUF metadata key", path.display()))?;

        let retained_charge = len_u64
            .checked_add(96)
            .context("metadata key budget overflow")?;
        self.budget.charge_retained(retained_charge)?;
        let mut owned = String::new();
        owned
            .try_reserve_exact(len)
            .context("failed to reserve retained metadata key")?;
        owned.push_str(key_str);
        Ok(owned)
    }

    /// Reads a tensor name onto a 63-byte stack buffer and validates length, UTF-8, and embedded
    /// NULs with ZERO heap allocation before validation succeeds.
    pub fn read_and_validate_tensor_name(&mut self, path: &Path) -> Result<String> {
        let len_u64 = self.read_u64()?;
        ensure!(
            len_u64 >= 1 && len_u64 <= MAX_TENSOR_NAME_BYTES as u64,
            "{}: GGUF tensor name length {len_u64} outside 1..={MAX_TENSOR_NAME_BYTES}",
            path.display()
        );
        ensure!(
            self.pos
                .checked_add(len_u64)
                .is_some_and(|end| end <= self.file_len),
            "{}: GGUF tensor name length {len_u64} exceeds remaining file bytes",
            path.display()
        );
        let len = usize::try_from(len_u64).context("tensor name length exceeds usize")?;
        let mut stack_buf = [0u8; MAX_TENSOR_NAME_BYTES];
        self.read_exact(&mut stack_buf[..len])?;
        let slice = &stack_buf[..len];
        ensure!(
            !slice.contains(&0),
            "{}: GGUF tensor name contains embedded NUL byte",
            path.display()
        );
        let name_str = std::str::from_utf8(slice).with_context(|| {
            format!("{}: GGUF tensor name contains invalid UTF-8", path.display())
        })?;
        validate_tensor_name(name_str)
            .with_context(|| format!("{}: invalid tensor name", path.display()))?;

        self.budget.charge_retained(len_u64)?;
        let mut owned = String::new();
        owned
            .try_reserve_exact(len)
            .context("failed to reserve retained tensor name")?;
        owned.push_str(name_str);
        Ok(owned)
    }

    pub fn read_val(&mut self, vtype: u32) -> Result<MetadataValue> {
        Ok(match vtype {
            0 => {
                let mut b = [0];
                self.read_exact(&mut b)?;
                MetadataValue::U8(b[0])
            }
            1 => {
                let mut b = [0];
                self.read_exact(&mut b)?;
                MetadataValue::I8(b[0] as i8)
            }
            2 => {
                let mut b = [0; 2];
                self.read_exact(&mut b)?;
                MetadataValue::U16(u16::from_le_bytes(b))
            }
            3 => {
                let mut b = [0; 2];
                self.read_exact(&mut b)?;
                MetadataValue::I16(i16::from_le_bytes(b))
            }
            4 => MetadataValue::U32(self.read_u32()?),
            5 => MetadataValue::I32(self.read_u32()? as i32),
            6 => MetadataValue::F32(f32::from_bits(self.read_u32()?)),
            7 => {
                let mut b = [0];
                self.read_exact(&mut b)?;
                ensure!(b[0] <= 1, "invalid GGUF bool value {}", b[0]);
                MetadataValue::Bool(b[0] != 0)
            }
            8 => MetadataValue::Str(self.read_value_string()?),
            10 => MetadataValue::U64(self.read_u64()?),
            11 => MetadataValue::I64(self.read_u64()? as i64),
            12 => MetadataValue::F64(f64::from_bits(self.read_u64()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let len = self.read_u64()?;
                let raw_bytes = self.read_array(elem_type, len)?;
                MetadataValue::Array {
                    elem_type,
                    raw_bytes,
                    len,
                }
            }
            other => bail!("unknown GGUF metadata value type {other}"),
        })
    }

    fn read_value_string(&mut self) -> Result<String> {
        let len_u64 = self.read_u64()?;
        ensure!(
            self.pos
                .checked_add(len_u64)
                .is_some_and(|end| end <= self.file_len),
            "GGUF string value length {len_u64} exceeds remaining file bytes"
        );
        let charge = len_u64.checked_add(32).context("GGUF string budget overflow")?;
        self.budget.charge_retained(charge)?;
        let len = usize::try_from(len_u64).context("GGUF string length exceeds usize")?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(len)
            .context("failed to reserve GGUF string value buffer")?;
        buf.resize(len, 0);
        self.read_exact(&mut buf)?;
        String::from_utf8(buf).context("GGUF string value contains invalid UTF-8")
    }

    fn read_array(&mut self, elem_type: u32, len: u64) -> Result<Vec<u8>> {
        ensure!(
            len <= MAX_ARRAY_LEN,
            "GGUF array length {len} exceeds maximum {MAX_ARRAY_LEN}"
        );
        let fixed_sz: Option<u64> = match elem_type {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4 | 5 | 6 => Some(4),
            10 | 11 | 12 => Some(8),
            _ => None,
        };
        if let Some(esz) = fixed_sz {
            let total_u64 = len
                .checked_mul(esz)
                .context("GGUF fixed array byte length overflow")?;
            ensure!(
                self.pos
                    .checked_add(total_u64)
                    .is_some_and(|end| end <= self.file_len),
                "GGUF fixed array length ({total_u64} B) exceeds remaining file bytes"
            );
            self.budget.charge_retained(total_u64)?;
            let total = usize::try_from(total_u64).context("GGUF array size exceeds usize")?;
            let mut buf = Vec::new();
            buf.try_reserve_exact(total)
                .context("failed to reserve GGUF fixed array buffer")?;
            buf.resize(total, 0);
            self.read_exact(&mut buf)?;
            if elem_type == 7 {
                for &b in &buf {
                    ensure!(b <= 1, "invalid GGUF bool array element {b}");
                }
            }
            return Ok(buf);
        }
        if elem_type == 8 {
            let prefix_bytes = len
                .checked_mul(8)
                .context("GGUF string array length prefix overflow")?;
            ensure!(
                self.pos
                    .checked_add(prefix_bytes)
                    .is_some_and(|end| end <= self.file_len),
                "GGUF string array ({len} items) exceeds remaining file bytes"
            );
            let mut out: Vec<u8> = Vec::new();
            if prefix_bytes > 0 {
                let init_cap = usize::try_from(prefix_bytes)
                    .context("GGUF string array initial capacity exceeds usize")?;
                if self.budget.check_peak_add(prefix_bytes).is_ok() {
                    out.try_reserve_exact(init_cap)
                        .context("failed to pre-reserve GGUF string array buffer")?;
                    let actual_cap = out.capacity() as u64;
                    self.budget.adjust_retained(0, actual_cap)?;
                }
            }
            for _ in 0..len {
                let slen_u64 = self.read_u64()?;
                ensure!(
                    self.pos
                        .checked_add(slen_u64)
                        .is_some_and(|end| end <= self.file_len),
                    "GGUF string array element length {slen_u64} exceeds remaining file bytes"
                );
                let slen =
                    usize::try_from(slen_u64).context("GGUF string array element exceeds usize")?;
                let add = 8usize
                    .checked_add(slen)
                    .context("GGUF string array destination size overflow")?;
                let needed = out
                    .len()
                    .checked_add(add)
                    .context("GGUF string array total length overflow")?;

                if needed > out.capacity() {
                    let old_cap = out.capacity() as u64;
                    let step_cap = next_string_array_cap(out.capacity(), needed);
                    let target_cap_u64 =
                        u64::try_from(step_cap).context("target cap exceeds u64")?;
                    if self.budget.check_peak_add(target_cap_u64).is_err() {
                        let needed_u64 = u64::try_from(needed).context("needed exceeds u64")?;
                        self.budget.check_peak_add(needed_u64)?;
                        out.try_reserve_exact(needed - out.len())
                            .context("failed to grow GGUF string array buffer")?;
                    } else {
                        out.try_reserve_exact(step_cap - out.len())
                            .context("failed to grow GGUF string array buffer")?;
                    }
                    let actual_cap = out.capacity() as u64;
                    self.budget.adjust_retained(old_cap, actual_cap)?;
                }

                out.extend_from_slice(&slen_u64.to_le_bytes());
                let start = out.len();
                out.resize(start + slen, 0);
                self.read_exact(&mut out[start..start + slen])?;
                std::str::from_utf8(&out[start..start + slen])
                    .context("GGUF string array element contains invalid UTF-8")?;
            }
            return Ok(out);
        }
        bail!("nested or unknown GGUF array elem_type={elem_type} is unsupported")
    }
}

/// Shared string-array capacity-growth step used by BOTH `CountReader` AND output header preflight!
pub(crate) fn next_string_array_cap(cur_cap: usize, needed: usize) -> usize {
    const MAX_GROWTH_STEP: usize = 4 * 1024 * 1024;
    let step_cap = if cur_cap == 0 {
        needed
    } else {
        cur_cap.saturating_add((cur_cap / 2).clamp(1, MAX_GROWTH_STEP))
    };
    needed.max(step_cap)
}
