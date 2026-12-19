//! Pure-Rust FIPS 180-4 SHA-256, RFC 2104 HMAC-SHA256, constant-time equality,
//! hex encoding/decoding, volatile zeroization, and OS CSPRNG nonce generation.
//!
//! Input: arbitrary byte slices, HMAC keys, and 32-byte hex/digest buffers.
//! Output: 32-byte SHA-256/HMAC digests, constant-time equality results, and OS random nonces.
//! Invariants: hardware-accelerated SHA-256 matches scalar FIPS 180-4 bit-for-bit, secret
//! key material is volatile-zeroized after HMAC use, and all-zero OS nonces are rejected.

mod sha256_hw;

use anyhow::{Context, bail, ensure};

pub use crate::handshake::{
    AUTH_PROTOCOL_VERSION, AuthInit, AuthReply, EdgeKind, FrameMacState, MAX_PEER_ID_BYTES,
    PeerCredentialPolicy, ReplayGuard, SecurityProfile, SessionKeys, StageRole,
    build_handshake_transcript, compute_auth_init_tag, compute_auth_reply_tag, derive_session_keys,
};

pub const SHA256_BYTES: usize = 32;
pub const HMAC_BLOCK_BYTES: usize = 64;
pub const NONCE_BYTES: usize = 32;

const SHA256_INIT: [u32; 8] = [
    0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
    0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
];

/// Streaming FIPS 180-4 SHA-256 hasher.
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub const fn new() -> Self {
        Self {
            state: SHA256_INIT,
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut input: &[u8]) {
        self.total_len = self.total_len.wrapping_add(input.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(input.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&input[..take]);
            self.buf_len += take;
            input = &input[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                sha256_hw::compress_blocks(&mut self.state, std::slice::from_ref(&block));
                self.buf_len = 0;
            }
        }
        let chunks = input.chunks_exact(64);
        let full_blocks = chunks.len();
        if full_blocks > 0 {
            // SAFETY: `[u8; 64]` has size 64 and alignment 1; `full_blocks * 64 <= input.len()`.
            let blocks: &[[u8; 64]] = unsafe {
                std::slice::from_raw_parts(input.as_ptr().cast::<[u8; 64]>(), full_blocks)
            };
            sha256_hw::compress_blocks(&mut self.state, blocks);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    pub fn finalize(mut self) -> [u8; SHA256_BYTES] {
        let total_bits = (self.total_len as u128) * 8;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            sha256_hw::compress_blocks(&mut self.state, std::slice::from_ref(&block));
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&(total_bits as u64).to_be_bytes());
        let block = self.buf;
        sha256_hw::compress_blocks(&mut self.state, std::slice::from_ref(&block));

        let mut out = [0u8; SHA256_BYTES];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    /// Volatile-zeroize internal SHA-256 chaining state and partial block buffer.
    pub(crate) fn zeroize(&mut self) {
        for word in &mut self.state {
            // SAFETY: `word` is a valid, aligned, exclusively borrowed `&mut u32`.
            unsafe {
                std::ptr::write_volatile(word, 0);
            }
        }
        zeroize_bytes(&mut self.buf);
        self.buf_len = 0;
        self.total_len = 0;
    }
}

/// One-shot FIPS 180-4 SHA-256 digest.
pub fn sha256(data: &[u8]) -> [u8; SHA256_BYTES] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

/// Lowercase hex encoding for a 32-byte digest.
pub fn hex_encode_32(bytes: &[u8; SHA256_BYTES]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Decode a 64-character hex string into a 32-byte array.
pub fn hex_decode_32(s: &str) -> anyhow::Result<[u8; SHA256_BYTES]> {
    ensure!(s.len() == 64, "expected 64-char hex string, got len {}", s.len());
    let bytes = s.as_bytes();
    let mut out = [0u8; SHA256_BYTES];
    for i in 0..SHA256_BYTES {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

#[inline]
fn hex_nibble(b: u8) -> anyhow::Result<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        other => bail!("invalid hex character 0x{other:02x}"),
    }
}

/// Zeroize a byte slice with volatile writes to discourage dead-store elimination.
pub fn zeroize_bytes(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        // SAFETY: `b` is a valid, aligned, exclusively borrowed `&mut u8`.
        unsafe {
            std::ptr::write_volatile(b, 0);
        }
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

/// Pre-keyed RFC 2104 HMAC-SHA256 state caching the inner (`ipad`) and outer (`opad`) SHA-256
/// prefix compressions once per session key to eliminate per-frame key-schedule and volatile
/// zeroization overhead on the hot path. Both cached states are volatile-zeroized on `Drop`.
#[derive(Clone)]
pub struct HmacSha256Key {
    inner_init: Sha256,
    outer_init: Sha256,
}

impl Drop for HmacSha256Key {
    fn drop(&mut self) {
        self.inner_init.zeroize();
        self.outer_init.zeroize();
    }
}

impl HmacSha256Key {
    pub fn new(key: &[u8]) -> Self {
        let mut key_block = [0u8; HMAC_BLOCK_BYTES];
        if key.len() > HMAC_BLOCK_BYTES {
            let digest = sha256(key);
            key_block[..SHA256_BYTES].copy_from_slice(&digest);
        } else {
            key_block[..key.len()].copy_from_slice(key);
        }

        let mut ipad = [0u8; HMAC_BLOCK_BYTES];
        let mut opad = [0u8; HMAC_BLOCK_BYTES];
        for i in 0..HMAC_BLOCK_BYTES {
            ipad[i] = key_block[i] ^ 0x36;
            opad[i] = key_block[i] ^ 0x5c;
        }

        let mut inner_init = Sha256::new();
        inner_init.update(&ipad);
        let mut outer_init = Sha256::new();
        outer_init.update(&opad);

        zeroize_bytes(&mut key_block);
        zeroize_bytes(&mut ipad);
        zeroize_bytes(&mut opad);

        Self {
            inner_init,
            outer_init,
        }
    }

    /// Compute HMAC-SHA256 over a single contiguous message slice.
    #[inline]
    pub fn mac_slice(&self, data: &[u8]) -> [u8; SHA256_BYTES] {
        let mut inner = self.inner_init.clone();
        inner.update(data);
        let inner_hash = inner.finalize();

        let mut outer = self.outer_init.clone();
        outer.update(&inner_hash);
        outer.finalize()
    }

    /// Compute HMAC-SHA256 over multiple message slices without concatenation.
    #[inline]
    pub fn mac_parts(&self, parts: &[&[u8]]) -> [u8; SHA256_BYTES] {
        let mut inner = self.inner_init.clone();
        for part in parts {
            inner.update(part);
        }
        let inner_hash = inner.finalize();

        let mut outer = self.outer_init.clone();
        outer.update(&inner_hash);
        outer.finalize()
    }
}

/// Pure-Rust RFC 2104 HMAC-SHA256 over a single message slice.
pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; SHA256_BYTES] {
    hmac_sha256_parts(key, &[data])
}

/// Pure-Rust RFC 2104 HMAC-SHA256 over multiple segments without concatenation.
pub fn hmac_sha256_parts(key: &[u8], parts: &[&[u8]]) -> [u8; SHA256_BYTES] {
    HmacSha256Key::new(key).mac_parts(parts)
}

/// Constant-time 32-byte equality check.
#[inline(never)]
pub fn ct_eq_32(a: &[u8; SHA256_BYTES], b: &[u8; SHA256_BYTES]) -> bool {
    let mut diff = 0u8;
    for i in 0..SHA256_BYTES {
        diff |= a[i] ^ b[i];
    }
    std::hint::black_box(diff) == 0
}

/// Generate a cryptographically secure 32-byte random nonce from the OS CSPRNG.
pub fn generate_nonce_32() -> anyhow::Result<[u8; NONCE_BYTES]> {
    let mut out = [0u8; NONCE_BYTES];
    fill_os_random(&mut out)?;
    ensure!(out != [0u8; NONCE_BYTES], "OS CSPRNG returned all-zero nonce");
    Ok(out)
}

#[cfg(windows)]
fn fill_os_random(dst: &mut [u8]) -> anyhow::Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
    // SAFETY: `BCryptGenRandom` matches the Windows `bcrypt.dll` `system` ABI signature
    // `(BCRYPT_ALG_HANDLE, PUCHAR, ULONG, ULONG) -> NTSTATUS`.
    #[link(name = "bcrypt")]
    unsafe extern "system" {
        fn BCryptGenRandom(
            h_algorithm: *mut std::ffi::c_void,
            pb_buffer: *mut u8,
            cb_buffer: u32,
            dw_flags: u32,
        ) -> i32;
    }
    let len = u32::try_from(dst.len()).context("random buffer too large")?;
    // SAFETY: `dst` is a non-empty valid mutable byte slice of length `len <= u32::MAX`, and
    // `h_algorithm` is NULL as required by `BCRYPT_USE_SYSTEM_PREFERRED_RNG`.
    let status = unsafe {
        BCryptGenRandom(
            std::ptr::null_mut(),
            dst.as_mut_ptr(),
            len,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    };
    ensure!(status >= 0, "BCryptGenRandom failed with NTSTATUS 0x{:08x}", status as u32);
    Ok(())
}

#[cfg(unix)]
fn fill_os_random(dst: &mut [u8]) -> anyhow::Result<()> {
    use std::io::Read;
    let mut f = std::fs::File::open("/dev/urandom").context("failed to open /dev/urandom")?;
    f.read_exact(dst).context("failed to read from /dev/urandom")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    fn scalar_sha256(data: &[u8]) -> [u8; SHA256_BYTES] {
        let mut state = SHA256_INIT;
        let mut chunks = data.chunks_exact(64);
        for chunk in &mut chunks {
            let mut block = [0u8; 64];
            block.copy_from_slice(chunk);
            sha256_hw::compress_block_scalar(&mut state, &block);
        }
        let rem = chunks.remainder();
        let mut buf = [0u8; 64];
        buf[..rem.len()].copy_from_slice(rem);
        buf[rem.len()] = 0x80;
        let len = rem.len() + 1;
        if len > 56 {
            sha256_hw::compress_block_scalar(&mut state, &buf);
            buf.fill(0);
        }
        let total_bits = (data.len() as u64) * 8;
        buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        sha256_hw::compress_block_scalar(&mut state, &buf);
        let mut out = [0u8; SHA256_BYTES];
        for (i, w) in state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    #[test]
    fn nist_fips_180_4_sha256_vectors() {
        assert_eq!(
            hex_encode_32(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode_32(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex_encode_32(&sha256(&[b'a'; 55])),
            "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"
        );
        assert_eq!(
            hex_encode_32(&sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            hex_encode_32(&sha256(&[b'a'; 64])),
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"
        );
        let mut h = Sha256::new();
        let chunk = [b'a'; 1000];
        for _ in 0..1000 {
            h.update(&chunk);
        }
        let digest = h.finalize();
        let hex = hex_encode_32(&digest);
        assert_eq!(hex, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
        assert_eq!(hex_decode_32(&hex).unwrap(), digest);
    }

    #[test]
    fn hw_matches_scalar_across_lengths_and_arbitrary_splits() {
        let mut payload = vec![0u8; 512];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = ((i * 73 + 19) ^ (i >> 3)) as u8;
        }
        for len in 0..=512 {
            let slice = &payload[..len];
            let expected = scalar_sha256(slice);
            assert_eq!(sha256(slice), expected, "one-shot mismatch at len={len}");
            for step in [1usize, 7, 13, 63, 64, 65, 128, 191] {
                let mut h = Sha256::new();
                for part in slice.chunks(step) {
                    h.update(part);
                }
                assert_eq!(
                    h.finalize(),
                    expected,
                    "split update mismatch at len={len}, step={step}"
                );
            }
        }
    }

    #[test]
    fn rfc_4231_hmac_sha256_vectors() {
        assert_eq!(
            hex_encode_32(&hmac_sha256(&[0x0bu8; 20], b"Hi There")),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        assert_eq!(
            hex_encode_32(&hmac_sha256(b"Jefe", b"what do ya want for nothing?")),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        assert_eq!(
            hex_encode_32(&hmac_sha256(&[0xaau8; 20], &[0xddu8; 50])),
            "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe"
        );
        let k4 = decode_hex("0102030405060708090a0b0c0d0e0f10111213141516171819");
        assert_eq!(
            hex_encode_32(&hmac_sha256(&k4, &[0xcdu8; 50])),
            "82558a389a443c0ea4cc819899f2083a85f0faa3e578f8077a2e3ff46729665b"
        );
        let mac5 = hex_encode_32(&hmac_sha256(&[0x0cu8; 20], b"Test With Truncation"));
        assert!(
            mac5.starts_with("a3b6167473100ee06e0c796c2955552b"),
            "unexpected RFC 4231 Case 5 MAC: {mac5}"
        );
        assert_eq!(
            hex_encode_32(&hmac_sha256(
                &[0xaau8; 131],
                b"Test Using Larger Than Block-Size Key - Hash Key First"
            )),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
        assert_eq!(
            hex_encode_32(&hmac_sha256(
                &[0xaau8; 131],
                b"This is a test using a larger than block-size key and a larger than block-size data. The key needs to be hashed before being used by the HMAC algorithm."
            )),
            "9b09ffa71b942fcb27635fbcd5b0e944bfdc63644f0713938a7f51535c3a35e2"
        );
    }
}
