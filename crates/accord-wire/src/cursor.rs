//! Shared little-endian binary cursor primitives for `ACRD v1` wire codecs.
//!
//! Input: raw byte slices with a mutable cursor offset (`&mut usize`), or mutable output `Vec<u8>`.
//! Output: bounds-checked little-endian scalars, 32-byte digests, validated booleans, bounded
//! length-prefixed UTF-8 strings, and zero-copy byte slices.
//! Invariants: all readers check `buf.len().saturating_sub(*off)` before indexing or allocating,
//! preventing integer overflow and pre-allocation DoS on untrusted frames.

use crate::crypto::SHA256_BYTES;
use anyhow::{Context, bail, ensure};

/// Read a single `u8` at `*off` and advance `*off` by 1.
#[inline]
pub(crate) fn read_u8(buf: &[u8], off: &mut usize) -> anyhow::Result<u8> {
    ensure!(*off < buf.len(), "unexpected EOF reading u8");
    let v = buf[*off];
    *off += 1;
    Ok(v)
}

/// Read a little-endian `u16` at `*off` and advance `*off` by 2.
#[inline]
pub(crate) fn read_u16_le(buf: &[u8], off: &mut usize) -> anyhow::Result<u16> {
    ensure!(buf.len().saturating_sub(*off) >= 2, "unexpected EOF reading u16");
    let v = u16::from_le_bytes([buf[*off], buf[*off + 1]]);
    *off += 2;
    Ok(v)
}

/// Read a little-endian `u32` at `*off` and advance `*off` by 4.
#[inline]
pub(crate) fn read_u32_le(buf: &[u8], off: &mut usize) -> anyhow::Result<u32> {
    ensure!(buf.len().saturating_sub(*off) >= 4, "unexpected EOF reading u32");
    let v = u32::from_le_bytes([buf[*off], buf[*off + 1], buf[*off + 2], buf[*off + 3]]);
    *off += 4;
    Ok(v)
}

/// Read a little-endian `u64` at `*off` and advance `*off` by 8.
#[inline]
pub(crate) fn read_u64_le(buf: &[u8], off: &mut usize) -> anyhow::Result<u64> {
    ensure!(buf.len().saturating_sub(*off) >= 8, "unexpected EOF reading u64");
    let v = u64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap());
    *off += 8;
    Ok(v)
}

/// Read a little-endian IEEE-754 `f32` at `*off` and advance `*off` by 4.
#[inline]
pub(crate) fn read_f32_le(buf: &[u8], off: &mut usize) -> anyhow::Result<f32> {
    Ok(f32::from_bits(read_u32_le(buf, off)?))
}

/// Borrow an exact `len`-byte slice at `*off` and advance `*off` by `len`.
///
/// Callers MUST validate untrusted `len` values against protocol caps before copying to a `Vec`.
#[inline]
pub(crate) fn read_bytes<'a>(
    buf: &'a [u8],
    off: &mut usize,
    len: usize,
    label: &str,
) -> anyhow::Result<&'a [u8]> {
    ensure!(buf.len().saturating_sub(*off) >= len, "truncated {label}");
    let slice = &buf[*off..*off + len];
    *off += len;
    Ok(slice)
}

/// Read an exact 32-byte digest or nonce at `*off` and advance `*off` by 32.
#[inline]
pub(crate) fn read_hash32(buf: &[u8], off: &mut usize) -> anyhow::Result<[u8; SHA256_BYTES]> {
    let slice = read_bytes(buf, off, SHA256_BYTES, "32-byte digest")?;
    let mut h = [0u8; SHA256_BYTES];
    h.copy_from_slice(slice);
    Ok(h)
}

/// Decode a canonical wire boolean (`0 => false`, `1 => true`, anything else fails).
#[inline]
pub(crate) fn decode_bool(v: u8, field: &str) -> anyhow::Result<bool> {
    match v {
        0 => Ok(false),
        1 => Ok(true),
        other => bail!("invalid boolean value {other} for {field}"),
    }
}

/// Read a single wire boolean byte at `*off` and advance `*off` by 1.
#[inline]
pub(crate) fn read_bool(buf: &[u8], off: &mut usize, field: &str) -> anyhow::Result<bool> {
    decode_bool(read_u8(buf, off)?, field)
}

/// Append a `u16` LE length-prefixed UTF-8 string to `out`.
pub(crate) fn push_len_str(out: &mut Vec<u8>, s: &str, label: &str) -> anyhow::Result<()> {
    let len = u16::try_from(s.len()).with_context(|| format!("{label} length overflow"))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

/// Read a `u16` LE length-prefixed UTF-8 string bounded by `min_len..=max_len`.
pub(crate) fn read_string(
    buf: &[u8],
    off: &mut usize,
    min_len: usize,
    max_len: usize,
    label: &str,
) -> anyhow::Result<String> {
    ensure!(buf.len().saturating_sub(*off) >= 2, "truncated {label} length");
    let len = read_u16_le(buf, off)? as usize;
    ensure!(
        len >= min_len && len <= max_len,
        "invalid {label} length {len}"
    );
    let raw = read_bytes(buf, off, len, &format!("{label} bytes"))?;
    let s = std::str::from_utf8(raw)
        .with_context(|| format!("invalid UTF-8 in {label}"))?
        .to_string();
    Ok(s)
}

/// Append a `u32` LE length-prefixed byte slice to `out`.
#[cfg(any(feature = "agent-rpc", test))]
pub(crate) fn push_u32_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    let len = u32::try_from(bytes.len()).expect("length-prefixed field exceeds u32::MAX");
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(bytes);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_and_slice_readers_roundtrip_and_reject_truncation() {
        let mut buf = Vec::new();
        buf.push(0x7Au8);
        buf.extend_from_slice(&0x1234u16.to_le_bytes());
        buf.extend_from_slice(&0x89AB_CDEFu32.to_le_bytes());
        buf.extend_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
        buf.extend_from_slice(&3.5f32.to_le_bytes());
        buf.push(1u8);
        buf.extend_from_slice(&[0xCCu8; 32]);
        push_len_str(&mut buf, "stage_0", "peer_id").unwrap();
        push_u32_bytes(&mut buf, b"abc");

        let mut off = 0usize;
        assert_eq!(read_u8(&buf, &mut off).unwrap(), 0x7A);
        assert_eq!(read_u16_le(&buf, &mut off).unwrap(), 0x1234);
        assert_eq!(read_u32_le(&buf, &mut off).unwrap(), 0x89AB_CDEF);
        assert_eq!(read_u64_le(&buf, &mut off).unwrap(), 0x0102_0304_0506_0708);
        assert_eq!(read_f32_le(&buf, &mut off).unwrap(), 3.5f32);
        assert!(read_bool(&buf, &mut off, "flag").unwrap());
        assert_eq!(read_hash32(&buf, &mut off).unwrap(), [0xCCu8; 32]);
        assert_eq!(read_string(&buf, &mut off, 1, 128, "peer_id").unwrap(), "stage_0");
        let n = read_u32_le(&buf, &mut off).unwrap() as usize;
        assert_eq!(read_bytes(&buf, &mut off, n, "raw").unwrap(), b"abc");
        assert_eq!(off, buf.len());

        // Strict EOF rejection.
        assert!(read_u8(&buf, &mut off).is_err());
        assert!(read_u16_le(&buf[..1], &mut 0usize).is_err());
        assert!(read_u32_le(&buf[..3], &mut 0usize).is_err());
        assert!(read_u64_le(&buf[..7], &mut 0usize).is_err());
        assert!(read_f32_le(&buf[..3], &mut 0usize).is_err());
        assert!(read_hash32(&buf[..31], &mut 0usize).is_err());
        assert!(decode_bool(2, "flag").is_err());
        assert!(read_string(&[0, 0], &mut 0usize, 1, 16, "id").is_err());
        assert!(read_string(&[20, 0], &mut 0usize, 1, 16, "id").is_err());
    }
}
