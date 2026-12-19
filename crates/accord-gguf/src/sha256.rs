//! Pure-Rust streaming FIPS 180-4 SHA-256 implementation for constant-memory
//! GGUF shard and sliced-output integrity verification.

use anyhow::{Context, Result};
use std::fs::File;
use std::io::Read;
use std::path::Path;

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const INITIAL_STATE: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const HASH_BUF_BYTES: usize = 1024 * 1024;

/// Streaming FIPS 180-4 SHA-256 hasher with O(1) memory footprint.
#[derive(Clone, Debug)]
pub struct Sha256Hasher {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
    pub fn new() -> Self {
        Self {
            state: INITIAL_STATE,
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);

        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&data[..need]);
            let block = self.buf;
            compress_blocks(&mut self.state, std::slice::from_ref(&block));
            self.buf_len = 0;
            data = &data[need..];
        }

        let chunks = data.chunks_exact(64);
        let full_blocks = chunks.len();
        if full_blocks > 0 {
            // SAFETY: `[u8; 64]` has size 64 and alignment 1; `full_blocks * 64 <= data.len()`.
            let blocks: &[[u8; 64]] = unsafe {
                std::slice::from_raw_parts(data.as_ptr().cast::<[u8; 64]>(), full_blocks)
            };
            compress_blocks(&mut self.state, blocks);
        }

        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let total_bits = (self.total_len as u128).wrapping_mul(8) as u64;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            compress_blocks(&mut self.state, std::slice::from_ref(&block));
            self.buf.fill(0);
        } else {
            self.buf[self.buf_len..56].fill(0);
        }
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buf;
        compress_blocks(&mut self.state, std::slice::from_ref(&block));

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

fn compress_blocks(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    if blocks.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("sha")
        && std::arch::is_x86_feature_detected!("ssse3")
        && std::arch::is_x86_feature_detected!("sse4.1")
    {
        unsafe {
            compress_x86_sha(state, blocks);
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if std::arch::is_aarch64_feature_detected!("sha2") {
        unsafe {
            compress_aarch64_sha2(state, blocks);
        }
        return;
    }
    compress_blocks_scalar(state, blocks);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
unsafe fn compress_x86_sha(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    use std::arch::x86_64::*;

    #[allow(unused_unsafe)]
    unsafe {
        let mut abef = _mm_set_epi32(
            state[0] as i32,
            state[1] as i32,
            state[4] as i32,
            state[5] as i32,
        );
        let mut cdgh = _mm_set_epi32(
            state[2] as i32,
            state[3] as i32,
            state[6] as i32,
            state[7] as i32,
        );
        let shuf_mask = _mm_set_epi64x(
            0x0c0d_0e0f_0809_0a0bu64 as i64,
            0x0405_0607_0001_0203u64 as i64,
        );

        macro_rules! rounds4 {
            ($msg:expr, $k_off:expr) => {{
                let k = _mm_loadu_si128(K.as_ptr().add($k_off).cast::<__m128i>());
                let wk = _mm_add_epi32($msg, k);
                cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
                let wk_hi = _mm_shuffle_epi32::<0x0E>(wk);
                abef = _mm_sha256rnds2_epu32(abef, cdgh, wk_hi);
            }};
        }

        macro_rules! schedule4 {
            ($m0:expr, $m1:expr, $m2:expr, $m3:expr) => {{
                let t = _mm_sha256msg1_epu32($m0, $m1);
                let t = _mm_add_epi32(t, _mm_alignr_epi8::<4>($m3, $m2));
                $m0 = _mm_sha256msg2_epu32(t, $m3);
            }};
        }

        for block in blocks {
            let abef_save = abef;
            let cdgh_save = cdgh;

            let ptr = block.as_ptr();
            let mut m0 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.cast::<__m128i>()), shuf_mask);
            let mut m1 =
                _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(16).cast::<__m128i>()), shuf_mask);
            let mut m2 =
                _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(32).cast::<__m128i>()), shuf_mask);
            let mut m3 =
                _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(48).cast::<__m128i>()), shuf_mask);

            rounds4!(m0, 0);
            rounds4!(m1, 4);
            rounds4!(m2, 8);
            rounds4!(m3, 12);

            schedule4!(m0, m1, m2, m3);
            rounds4!(m0, 16);
            schedule4!(m1, m2, m3, m0);
            rounds4!(m1, 20);
            schedule4!(m2, m3, m0, m1);
            rounds4!(m2, 24);
            schedule4!(m3, m0, m1, m2);
            rounds4!(m3, 28);

            schedule4!(m0, m1, m2, m3);
            rounds4!(m0, 32);
            schedule4!(m1, m2, m3, m0);
            rounds4!(m1, 36);
            schedule4!(m2, m3, m0, m1);
            rounds4!(m2, 40);
            schedule4!(m3, m0, m1, m2);
            rounds4!(m3, 44);

            schedule4!(m0, m1, m2, m3);
            rounds4!(m0, 48);
            schedule4!(m1, m2, m3, m0);
            rounds4!(m1, 52);
            schedule4!(m2, m3, m0, m1);
            rounds4!(m2, 56);
            schedule4!(m3, m0, m1, m2);
            rounds4!(m3, 60);

            abef = _mm_add_epi32(abef, abef_save);
            cdgh = _mm_add_epi32(cdgh, cdgh_save);
        }

        let mut out_abef = [0u32; 4];
        let mut out_cdgh = [0u32; 4];
        _mm_storeu_si128(out_abef.as_mut_ptr().cast::<__m128i>(), abef);
        _mm_storeu_si128(out_cdgh.as_mut_ptr().cast::<__m128i>(), cdgh);
        state[0] = out_abef[3];
        state[1] = out_abef[2];
        state[2] = out_cdgh[3];
        state[3] = out_cdgh[2];
        state[4] = out_abef[1];
        state[5] = out_abef[0];
        state[6] = out_cdgh[1];
        state[7] = out_cdgh[0];
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "sha2")]
unsafe fn compress_aarch64_sha2(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    use std::arch::aarch64::*;

    #[allow(unused_unsafe)]
    unsafe {
        let mut abcd = vld1q_u32(state.as_ptr());
        let mut efgh = vld1q_u32(state.as_ptr().add(4));

        macro_rules! rounds4 {
            ($msg:expr, $k_off:expr) => {{
                let wk = vaddq_u32($msg, vld1q_u32(K.as_ptr().add($k_off)));
                let prev = abcd;
                abcd = vsha256hq_u32(prev, efgh, wk);
                efgh = vsha256h2q_u32(efgh, prev, wk);
            }};
        }

        macro_rules! schedule4 {
            ($m0:expr, $m1:expr, $m2:expr, $m3:expr) => {{
                $m0 = vsha256su0q_u32($m0, $m1);
                $m0 = vsha256su1q_u32($m0, $m2, $m3);
            }};
        }

        for block in blocks {
            let abcd_save = abcd;
            let efgh_save = efgh;

            let ptr = block.as_ptr();
            let mut m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr)));
            let mut m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr.add(16))));
            let mut m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr.add(32))));
            let mut m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr.add(48))));

            rounds4!(m0, 0);
            rounds4!(m1, 4);
            rounds4!(m2, 8);
            rounds4!(m3, 12);

            schedule4!(m0, m1, m2, m3);
            rounds4!(m0, 16);
            schedule4!(m1, m2, m3, m0);
            rounds4!(m1, 20);
            schedule4!(m2, m3, m0, m1);
            rounds4!(m2, 24);
            schedule4!(m3, m0, m1, m2);
            rounds4!(m3, 28);

            schedule4!(m0, m1, m2, m3);
            rounds4!(m0, 32);
            schedule4!(m1, m2, m3, m0);
            rounds4!(m1, 36);
            schedule4!(m2, m3, m0, m1);
            rounds4!(m2, 40);
            schedule4!(m3, m0, m1, m2);
            rounds4!(m3, 44);

            schedule4!(m0, m1, m2, m3);
            rounds4!(m0, 48);
            schedule4!(m1, m2, m3, m0);
            rounds4!(m1, 52);
            schedule4!(m2, m3, m0, m1);
            rounds4!(m2, 56);
            schedule4!(m3, m0, m1, m2);
            rounds4!(m3, 60);

            abcd = vaddq_u32(abcd, abcd_save);
            efgh = vaddq_u32(efgh, efgh_save);
        }

        vst1q_u32(state.as_mut_ptr(), abcd);
        vst1q_u32(state.as_mut_ptr().add(4), efgh);
    }
}

fn compress_blocks_scalar(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    for block in blocks {
        compress_block_scalar(state, block);
    }
}

fn compress_block_scalar(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (i, chunk) in block.chunks_exact(4).enumerate() {
        w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Computes SHA-256 of an in-memory byte slice.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256Hasher::new();
    h.update(data);
    h.finalize()
}

/// Streams bytes from any reader and returns `(byte_count, sha256_digest)` with O(1) memory.
pub fn compute_reader_size_and_sha256<R: Read>(reader: &mut R) -> Result<(u64, [u8; 32])> {
    let mut hasher = Sha256Hasher::new();
    let mut buf = vec![0u8; HASH_BUF_BYTES];
    let mut total = 0u64;
    loop {
        let n = reader.read(&mut buf).context("failed reading stream for SHA-256")?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total = total.checked_add(n as u64).context("file byte count overflow")?;
    }
    Ok((total, hasher.finalize()))
}

/// Streams a file from disk and returns `(file_size_bytes, sha256_digest)`.
pub fn compute_file_size_and_sha256(path: &Path) -> Result<(u64, [u8; 32])> {
    let mut file = File::open(path)
        .with_context(|| format!("failed to open {} for SHA-256 verification", path.display()))?;
    compute_reader_size_and_sha256(&mut file)
        .with_context(|| format!("failed reading {} for SHA-256", path.display()))
}

/// Streams a file from disk and returns its SHA-256 digest without loading it into RAM.
pub fn compute_file_sha256(path: &Path) -> Result<[u8; 32]> {
    let (_, digest) = compute_file_size_and_sha256(path)?;
    Ok(digest)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8; 32]) -> String {
        let mut s = String::with_capacity(64);
        for b in bytes {
            s.push_str(&format!("{b:02x}"));
        }
        s
    }

    fn scalar_sha256(data: &[u8]) -> [u8; 32] {
        let mut state = INITIAL_STATE;
        let mut chunks = data.chunks_exact(64);
        for chunk in &mut chunks {
            let mut block = [0u8; 64];
            block.copy_from_slice(chunk);
            compress_block_scalar(&mut state, &block);
        }
        let rem = chunks.remainder();
        let mut buf = [0u8; 64];
        buf[..rem.len()].copy_from_slice(rem);
        buf[rem.len()] = 0x80;
        if rem.len() + 1 > 56 {
            compress_block_scalar(&mut state, &buf);
            buf.fill(0);
        }
        let total_bits = (data.len() as u64) * 8;
        buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        compress_block_scalar(&mut state, &buf);
        let mut out = [0u8; 32];
        for (i, w) in state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    #[test]
    fn fips_180_4_vectors_and_boundaries() {
        assert_eq!(
            hex(&sha256_bytes(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&sha256_bytes(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(&sha256_bytes(&[b'a'; 55])),
            "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"
        );
        assert_eq!(
            hex(&sha256_bytes(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            hex(&sha256_bytes(&[b'a'; 64])),
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"
        );
        let mut h = Sha256Hasher::new();
        let chunk = [b'a'; 1000];
        for _ in 0..1000 {
            h.update(&chunk);
        }
        assert_eq!(
            hex(&h.finalize()),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn hw_matches_scalar_over_lengths_0_to_512_and_splits() {
        let mut payload = vec![0u8; 512];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = ((i * 53 + 11) ^ (i >> 2)) as u8;
        }
        for len in 0..=512 {
            let slice = &payload[..len];
            let expected = scalar_sha256(slice);
            assert_eq!(sha256_bytes(slice), expected, "mismatch at len={len}");
            for step in [1usize, 7, 13, 63, 64, 65, 128, 191] {
                let mut h = Sha256Hasher::new();
                for part in slice.chunks(step) {
                    h.update(part);
                }
                assert_eq!(h.finalize(), expected, "split mismatch len={len}, step={step}");
            }
        }
    }
}
