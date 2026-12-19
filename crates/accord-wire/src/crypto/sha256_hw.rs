//! FIPS 180-4 SHA-256 block compression kernels with runtime hardware dispatch (`x86_64`
//! SHA-NI and little-endian `aarch64` ARMv8 SHA2) plus portable scalar fallback.
//!
//! Input: mutable 8-word SHA-256 state (`[u32; 8]`) and a slice of 64-byte message blocks.
//! Output: updated SHA-256 compression state matching FIPS 180-4 bit-for-bit.
//! Invariants: hardware kernels are invoked only after runtime feature detection confirms
//! the required ISA extensions.

const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

pub(super) fn compress_blocks(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    if blocks.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("sha")
        && std::arch::is_x86_feature_detected!("ssse3")
        && std::arch::is_x86_feature_detected!("sse4.1")
    {
        // SAFETY: runtime check verified `sha`, `ssse3`, and `sse4.1`, and `sse2` is baseline on `x86_64`.
        unsafe {
            compress_x86_sha(state, blocks);
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if std::arch::is_aarch64_feature_detected!("sha2") {
        // SAFETY: runtime check verified `sha2` (and NEON is mandatory on `aarch64`).
        unsafe {
            compress_aarch64_sha2(state, blocks);
        }
        return;
    }
    compress_blocks_scalar(state, blocks);
}

/// SHA-NI hardware-accelerated SHA-256 block compression for `x86_64`.
///
/// # Safety
/// - The current CPU must support `sha`, `sse2`, `ssse3`, and `sse4.1`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
unsafe fn compress_x86_sha(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    use std::arch::x86_64::*;

    // SAFETY: CPU features `sha, sse2, ssse3, sse4.1` are enabled by `#[target_feature]`;
    // `SHA256_K` loads use fixed offsets `0..=60` in `[u32; 64]` (16 bytes each), `block` loads
    // use offsets `0, 16, 32, 48` in `[u8; 64]`, and stores write 16 bytes into `[u32; 4]`.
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
                let k = _mm_loadu_si128(SHA256_K.as_ptr().add($k_off).cast::<__m128i>());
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

/// ARMv8 SHA2 hardware-accelerated SHA-256 block compression for little-endian `aarch64`.
///
/// # Safety
/// - The current CPU must support the `sha2` target feature.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "sha2")]
unsafe fn compress_aarch64_sha2(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    use std::arch::aarch64::*;

    // SAFETY: `sha2` (and baseline NEON) are enabled by `#[target_feature]`; `state` loads/stores
    // access `[0..4]` and `[4..8]` of `&mut [u32; 8]`, `SHA256_K` loads use offsets `0..=60` in
    // `[u32; 64]`, and `block` loads use offsets `0, 16, 32, 48` in `[u8; 64]`.
    #[allow(unused_unsafe)]
    unsafe {
        let mut abcd = vld1q_u32(state.as_ptr());
        let mut efgh = vld1q_u32(state.as_ptr().add(4));

        macro_rules! rounds4 {
            ($msg:expr, $k_off:expr) => {{
                let wk = vaddq_u32($msg, vld1q_u32(SHA256_K.as_ptr().add($k_off)));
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

pub(super) fn compress_block_scalar(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        let off = i * 4;
        w[i] = u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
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
            .wrapping_add(SHA256_K[i])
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
