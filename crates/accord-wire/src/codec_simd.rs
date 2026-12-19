//! SIMD-accelerated (x86_64 AVX2+F16C, AArch64 NEON+FP16) activation codecs and a persistent
//! lightweight worker pool matching scalar `ggml` rounding and strict non-finite rejection
//! bit-for-bit.
//!
//! Input: row-aligned `f32` slices or wire byte slices validated to exact matrix byte counts.
//! Output: encoded bytes in `MaybeUninit<u8>` slices or decoded finite `f32` slices.
//! Invariants: hot calls never spawn OS threads; the pool runs chunk 0 on the caller thread,
//! falls back to single-threaded SIMD if another caller holds the pool, and uses a drop guard
//! so borrowed slices always outlive every worker even if chunk 0 panics.

use crate::codec::{FP16_MAX_FINITE, Q8_0_BLOCK, Q8_0_BLOCK_BYTES, WireDType};
use anyhow::{anyhow, bail, ensure};
use half::{bf16, f16};
use std::mem::MaybeUninit;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// Minimum elements to fan out compute-heavy `Q8_0` across the persistent worker pool.
pub(crate) const PARALLEL_MIN_ELEMS_Q8: usize = 262_144;
/// Minimum elements to fan out bandwidth-bound float codecs (`F32`/`BF16`/`F16`).
pub(crate) const PARALLEL_MIN_ELEMS_FLOAT: usize = 524_288;
const MAX_CODEC_THREADS: usize = 8;
const MAX_Q8_AMAX_BITS: u32 = (FP16_MAX_FINITE * 127.0f32).to_bits();

struct ChunkJob {
    is_encode: bool,
    quant: WireDType,
    src_ptr: usize,
    src_len: usize,
    dst_ptr: usize,
    dst_len: usize,
    n_rows: usize,
    row_width: usize,
    row_offset: usize,
}

struct BatchDone {
    remaining: AtomicUsize,
    mu: Mutex<()>,
    cv: Condvar,
}

struct WorkerSlot {
    wake_mu: Mutex<(u64, Option<ChunkJob>)>,
    wake_cv: Condvar,
    result: Mutex<Option<anyhow::Result<()>>>,
}

struct CodecPool {
    dispatch_lock: Mutex<()>,
    done: Arc<BatchDone>,
    workers: Vec<Arc<WorkerSlot>>,
}

struct WaitGuard<'a>(&'a BatchDone, bool);

impl WaitGuard<'_> {
    fn wait(&mut self) {
        if self.1 {
            return;
        }
        self.1 = true;
        for _ in 0..128 {
            if self.0.remaining.load(Ordering::Acquire) == 0 {
                return;
            }
            std::hint::spin_loop();
        }
        let mut g = self.0.mu.lock().unwrap_or_else(|e| e.into_inner());
        while self.0.remaining.load(Ordering::Acquire) != 0 {
            g = self.0.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl Drop for WaitGuard<'_> {
    fn drop(&mut self) {
        self.wait();
    }
}

fn cached_max_threads() -> usize {
    static MAX_THREADS: OnceLock<usize> = OnceLock::new();
    *MAX_THREADS.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, MAX_CODEC_THREADS)
    })
}

fn run_chunk_job(j: ChunkJob) -> anyhow::Result<()> {
    if j.is_encode {
        // SAFETY: caller keeps `src`/`dst` alive until `WaitGuard` observes `remaining == 0`;
        // every dispatched worker receives a strictly disjoint row subslice.
        let src = unsafe { std::slice::from_raw_parts(j.src_ptr as *const f32, j.src_len) };
        let dst = unsafe { std::slice::from_raw_parts_mut(j.dst_ptr as *mut MaybeUninit<u8>, j.dst_len) };
        encode_chunk_dispatch(j.quant, src, j.n_rows, j.row_width, j.row_offset, dst)
    } else {
        // SAFETY: same lifetime and disjointness guarantee as the encode branch above.
        let src = unsafe { std::slice::from_raw_parts(j.src_ptr as *const u8, j.src_len) };
        let dst = unsafe { std::slice::from_raw_parts_mut(j.dst_ptr as *mut f32, j.dst_len) };
        decode_chunk_dispatch(j.quant, src, j.n_rows, j.row_width, j.row_offset, dst)
    }
}

fn codec_pool() -> &'static CodecPool {
    static POOL: OnceLock<CodecPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let n_workers = cached_max_threads().saturating_sub(1);
        let done = Arc::new(BatchDone {
            remaining: AtomicUsize::new(0),
            mu: Mutex::new(()),
            cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(n_workers);
        for idx in 0..n_workers {
            let slot = Arc::new(WorkerSlot {
                wake_mu: Mutex::new((0, None)),
                wake_cv: Condvar::new(),
                result: Mutex::new(None),
            });
            let (ws, wd) = (Arc::clone(&slot), Arc::clone(&done));
            if std::thread::Builder::new().name(format!("accord-codec-{idx}")).spawn(move || {
                let mut seen = 0u64;
                loop {
                    let job = {
                        let mut g = ws.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
                        while g.0 == seen {
                            g = ws.wake_cv.wait(g).unwrap_or_else(|e| e.into_inner());
                        }
                        seen = g.0;
                        g.1.take()
                    };
                    if let Some(job) = job {
                        let res = catch_unwind(AssertUnwindSafe(|| run_chunk_job(job)))
                            .unwrap_or_else(|_| Err(anyhow!("codec worker panicked")));
                        *ws.result.lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                        if wd.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                            drop(wd.mu.lock().unwrap_or_else(|e| e.into_inner()));
                            wd.cv.notify_one();
                        }
                    }
                }
            }).is_ok() {
                workers.push(slot);
            }
        }
        CodecPool { dispatch_lock: Mutex::new(()), done, workers }
    })
}

fn parallel_threads_for(quant: WireDType, n_rows: usize, total_elems: usize) -> usize {
    let min_e = match quant {
        WireDType::Q8_0 => PARALLEL_MIN_ELEMS_Q8,
        _ => PARALLEL_MIN_ELEMS_FLOAT,
    };
    let max_t = cached_max_threads();
    if n_rows < 4 || total_elems < min_e || max_t <= 1 {
        return 1;
    }
    (total_elems / 262_144).clamp(2, max_t).min(n_rows)
}

fn try_run_parallel(
    is_encode: bool, quant: WireDType, src_base: usize, dst_base: usize,
    n_rows: usize, row_width: usize, row_bytes: usize, n_threads: usize,
) -> Option<anyhow::Result<()>> {
    let pool = codec_pool();
    let _guard = pool.dispatch_lock.try_lock().ok()?;
    let active = n_threads.min(pool.workers.len() + 1).min(n_rows);
    if active <= 1 {
        return None;
    }
    let (s_re, s_eb, d_re, d_eb) = if is_encode { (row_width, 4, row_bytes, 1) } else { (row_bytes, 1, row_width, 4) };
    let rows_per = n_rows.div_ceil(active);
    let (mut chunks, mut n_chunks, mut off) = ([(0usize, 0usize); MAX_CODEC_THREADS], 0usize, 0usize);
    while off < n_rows {
        let take = rows_per.min(n_rows - off);
        chunks[n_chunks] = (off, take);
        n_chunks += 1;
        off += take;
    }
    let mk = |r_off: usize, take: usize| ChunkJob {
        is_encode, quant, row_width, n_rows: take, row_offset: r_off,
        src_ptr: src_base + r_off * s_re * s_eb, src_len: take * s_re,
        dst_ptr: dst_base + r_off * d_re * d_eb, dst_len: take * d_re,
    };
    let active_workers = n_chunks - 1;
    pool.done.remaining.store(active_workers, Ordering::Release);
    for (w_idx, &(r_off, take)) in chunks[1..n_chunks].iter().enumerate() {
        let slot = &pool.workers[w_idx];
        let mut g = slot.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
        g.1 = Some(mk(r_off, take));
        g.0 = g.0.wrapping_add(1);
        drop(g);
        slot.wake_cv.notify_one();
    }
    let mut wg = WaitGuard(&pool.done, false);
    let r0 = run_chunk_job(mk(chunks[0].0, chunks[0].1));
    wg.wait();
    let mut first_err = r0.err();
    for slot in &pool.workers[..active_workers] {
        if let Some(Err(e)) = slot.result.lock().unwrap_or_else(|e| e.into_inner()).take() {
            first_err.get_or_insert(e);
        }
    }
    Some(first_err.map_or(Ok(()), Err))
}

/// Encode `[n_rows, row_width]` `f32` values into an uninitialized byte buffer `dst`.
///
/// On `Ok(())`, every byte of `dst` has been initialized. On `Err(_)`, `dst` may be partially
/// written and callers MUST NOT expose it as initialized bytes.
pub(crate) fn encode_matrix_uninit(
    quant: WireDType, src: &[f32], n_rows: usize, row_width: usize, dst: &mut [MaybeUninit<u8>],
) -> anyhow::Result<()> {
    if n_rows == 0 || row_width == 0 {
        return Ok(());
    }
    let total_elems = n_rows.checked_mul(row_width).expect("matrix element count overflow");
    assert_eq!(src.len(), total_elems);
    assert_eq!(dst.len(), quant.encoded_matrix_bytes(n_rows, row_width)?);
    let n_threads = parallel_threads_for(quant, n_rows, total_elems);
    if n_threads > 1 {
        let rb = quant.encoded_matrix_bytes(1, row_width)?;
        if let Some(r) = try_run_parallel(true, quant, src.as_ptr() as usize, dst.as_mut_ptr() as usize, n_rows, row_width, rb, n_threads) {
            return r;
        }
    }
    encode_chunk_dispatch(quant, src, n_rows, row_width, 0, dst)
}

/// Decode `[n_rows, row_width]` activations from `src` into `dst`.
pub(crate) fn decode_matrix(
    quant: WireDType, src: &[u8], n_rows: usize, row_width: usize, dst: &mut [f32],
) -> anyhow::Result<()> {
    if n_rows == 0 || row_width == 0 {
        return Ok(());
    }
    let total_elems = n_rows.checked_mul(row_width).expect("matrix element count overflow");
    assert_eq!(dst.len(), total_elems);
    assert_eq!(src.len(), quant.encoded_matrix_bytes(n_rows, row_width)?);
    let n_threads = parallel_threads_for(quant, n_rows, total_elems);
    if n_threads > 1 {
        let rb = quant.encoded_matrix_bytes(1, row_width)?;
        if let Some(r) = try_run_parallel(false, quant, src.as_ptr() as usize, dst.as_mut_ptr() as usize, n_rows, row_width, rb, n_threads) {
            return r;
        }
    }
    decode_chunk_dispatch(quant, src, n_rows, row_width, 0, dst)
}

fn encode_chunk_dispatch(
    quant: WireDType, src: &[f32], n_rows: usize, row_width: usize, row_offset: usize, dst: &mut [MaybeUninit<u8>],
) -> anyhow::Result<()> {
    #[cfg(target_arch = "x86_64")]
    {
        let (avx2, f16c) = (is_x86_feature_detected!("avx2"), is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c"));
        match quant {
            // SAFETY: runtime CPU checks verified `avx2` (+ `f16c`); caller validated slice lengths.
            WireDType::F32 if avx2 => return unsafe { crate::codec_x86::encode_f32_avx2(src, row_offset * row_width, dst) },
            WireDType::Bf16 if avx2 => return unsafe { crate::codec_x86::encode_bf16_avx2(src, row_offset * row_width, dst) },
            WireDType::F16 if f16c => return unsafe { crate::codec_x86::encode_f16_avx2_f16c(src, row_offset * row_width, dst) },
            WireDType::Q8_0 if f16c => return unsafe { crate::codec_x86::encode_q8_0_avx2_f16c(src, n_rows, row_width, row_offset, dst) },
            _ => {}
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        let fp16 = std::arch::is_aarch64_feature_detected!("fp16");
        return match quant {
            // SAFETY: baseline NEON is mandatory on AArch64; `*_fp16` gated on runtime `fp16`.
            WireDType::F32 => unsafe { crate::codec_aarch64::encode_f32_neon(src, row_offset * row_width, dst) },
            WireDType::Bf16 => unsafe { crate::codec_aarch64::encode_bf16_neon(src, row_offset * row_width, dst) },
            WireDType::F16 if fp16 => unsafe { crate::codec_aarch64::encode_f16_neon_fp16(src, row_offset * row_width, dst) },
            WireDType::F16 => unsafe { crate::codec_aarch64::encode_f16_neon(src, row_offset * row_width, dst) },
            WireDType::Q8_0 if fp16 => unsafe { crate::codec_aarch64::encode_q8_0_neon_fp16(src, n_rows, row_width, row_offset, dst) },
            WireDType::Q8_0 => unsafe { crate::codec_aarch64::encode_q8_0_neon(src, n_rows, row_width, row_offset, dst) },
            WireDType::None => unreachable!(),
        };
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    encode_chunk_scalar(quant, src, n_rows, row_width, row_offset, dst)
}

fn decode_chunk_dispatch(
    quant: WireDType, src: &[u8], n_rows: usize, row_width: usize, row_offset: usize, dst: &mut [f32],
) -> anyhow::Result<()> {
    #[cfg(target_arch = "x86_64")]
    {
        let (avx2, f16c) = (is_x86_feature_detected!("avx2"), is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c"));
        match quant {
            // SAFETY: runtime CPU checks verified `avx2` (+ `f16c`); caller validated slice lengths.
            WireDType::F32 if avx2 => return unsafe { crate::codec_x86::decode_f32_avx2(src, row_offset * row_width, dst) },
            WireDType::Bf16 if avx2 => return unsafe { crate::codec_x86::decode_bf16_avx2(src, row_offset * row_width, dst) },
            WireDType::F16 if f16c => return unsafe { crate::codec_x86::decode_f16_avx2_f16c(src, row_offset * row_width, dst) },
            WireDType::Q8_0 if f16c => return unsafe { crate::codec_x86::decode_q8_0_avx2_f16c(src, n_rows, row_width, row_offset, dst) },
            _ => {}
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        let fp16 = std::arch::is_aarch64_feature_detected!("fp16");
        return match quant {
            // SAFETY: baseline NEON is mandatory on AArch64; `*_fp16` gated on runtime `fp16`.
            WireDType::F32 => unsafe { crate::codec_aarch64::decode_f32_neon(src, row_offset * row_width, dst) },
            WireDType::Bf16 => unsafe { crate::codec_aarch64::decode_bf16_neon(src, row_offset * row_width, dst) },
            WireDType::F16 if fp16 => unsafe { crate::codec_aarch64::decode_f16_neon_fp16(src, row_offset * row_width, dst) },
            WireDType::F16 => unsafe { crate::codec_aarch64::decode_f16_neon(src, row_offset * row_width, dst) },
            WireDType::Q8_0 if fp16 => unsafe { crate::codec_aarch64::decode_q8_0_neon_fp16(src, n_rows, row_width, row_offset, dst) },
            WireDType::Q8_0 => unsafe { crate::codec_aarch64::decode_q8_0_neon(src, n_rows, row_width, row_offset, dst) },
            WireDType::None => unreachable!(),
        };
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    decode_chunk_scalar(quant, src, n_rows, row_width, row_offset, dst)
}

#[cold]
pub(crate) fn fail_bad_float_in(quant: WireDType, src: &[f32], elem_offset: usize) -> anyhow::Result<()> {
    for (idx, &v) in src.iter().enumerate() {
        let pos = elem_offset + idx;
        match quant {
            WireDType::F32 => ensure!(v.is_finite(), "non-finite F32 input at element {pos}: {v}"),
            WireDType::Bf16 => {
                ensure!(v.is_finite(), "non-finite BF16 input at element {pos}: {v}");
                ensure!(bf16::from_f32(v).is_finite(), "BF16 conversion overflowed to non-finite at element {pos}: {v}");
            }
            WireDType::F16 => {
                ensure!(v.is_finite(), "non-finite F16 input at element {pos}: {v}");
                ensure!(f16::from_f32(v).is_finite(), "F16 conversion overflowed to non-finite at element {pos}: {v}");
            }
            _ => unreachable!(),
        }
    }
    bail!("non-finite {quant:?} input near element {elem_offset}")
}

#[cold]
pub(crate) fn fail_bad_float_wire(quant: WireDType, src: &[u8], elem_offset: usize) -> anyhow::Result<()> {
    match quant {
        WireDType::F32 => for (i, b) in src.chunks_exact(4).enumerate() {
            ensure!(f32::from_le_bytes([b[0], b[1], b[2], b[3]]).is_finite(), "incoming non-finite F32 at element {}", elem_offset + i);
        },
        WireDType::Bf16 => for (i, b) in src.chunks_exact(2).enumerate() {
            ensure!(bf16::from_le_bytes([b[0], b[1]]).is_finite(), "incoming non-finite BF16 at element {}", elem_offset + i);
        },
        WireDType::F16 => for (i, b) in src.chunks_exact(2).enumerate() {
            ensure!(f16::from_le_bytes([b[0], b[1]]).is_finite(), "incoming non-finite F16 at element {}", elem_offset + i);
        },
        _ => unreachable!(),
    }
    bail!("incoming non-finite {quant:?} near element {elem_offset}")
}

#[inline]
pub(crate) fn write_bytes_uninit(dst: &mut [MaybeUninit<u8>], bytes: &[u8]) {
    assert_eq!(dst.len(), bytes.len());
    // SAFETY: `MaybeUninit<u8>` has identical layout to `u8`, slices do not overlap, lengths match.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.as_mut_ptr() as *mut u8, bytes.len()) };
}

#[inline]
pub(crate) fn zero_uninit(dst: &mut [MaybeUninit<u8>]) {
    // SAFETY: `MaybeUninit<u8>` has identical layout to `u8`; writing zeroes initializes all bytes.
    unsafe { std::ptr::write_bytes(dst.as_mut_ptr() as *mut u8, 0, dst.len()) };
}

#[cfg_attr(all(target_arch = "aarch64", target_endian = "little"), allow(dead_code))]
pub(crate) fn encode_chunk_scalar(
    quant: WireDType, src: &[f32], _n_rows: usize, row_width: usize, row_offset: usize, dst: &mut [MaybeUninit<u8>],
) -> anyhow::Result<()> {
    const EXP_MASK: u32 = 0x7F80_0000;
    let elem_offset = row_offset * row_width;
    match quant {
        WireDType::None => unreachable!(),
        WireDType::F32 => {
            let mut bad = 0u32;
            for (&v, out) in src.iter().zip(dst.chunks_exact_mut(4)) {
                let bits = v.to_bits();
                bad |= ((bits & EXP_MASK) == EXP_MASK) as u32;
                write_bytes_uninit(out, &bits.to_le_bytes());
            }
            if bad != 0 { return fail_bad_float_in(WireDType::F32, src, elem_offset); }
        }
        WireDType::Bf16 => {
            let mut bad = 0u32;
            for (&v, out) in src.iter().zip(dst.chunks_exact_mut(2)) {
                let bits = v.to_bits();
                let b = (bits.wrapping_add(0x7FFFu32 + ((bits >> 16) & 1)) >> 16) as u16;
                bad |= (((bits & EXP_MASK) == EXP_MASK) as u32) | (((b & 0x7F80) == 0x7F80) as u32);
                write_bytes_uninit(out, &b.to_le_bytes());
            }
            if bad != 0 { return fail_bad_float_in(WireDType::Bf16, src, elem_offset); }
        }
        WireDType::F16 => {
            let mut bad = 0u32;
            for (&v, out) in src.iter().zip(dst.chunks_exact_mut(2)) {
                let hb = f16::from_f32(v).to_bits();
                bad |= ((hb & 0x7C00) == 0x7C00) as u32;
                write_bytes_uninit(out, &hb.to_le_bytes());
            }
            if bad != 0 { return fail_bad_float_in(WireDType::F16, src, elem_offset); }
        }
        WireDType::Q8_0 => {
            debug_assert_eq!(MAX_Q8_AMAX_BITS, (FP16_MAX_FINITE * 127.0f32).to_bits());
            let bpr = row_width / Q8_0_BLOCK;
            for (gblk, (block, out_blk)) in src.chunks_exact(Q8_0_BLOCK).zip(dst.chunks_exact_mut(Q8_0_BLOCK_BYTES)).enumerate() {
                let amax_bits = block.iter().fold(0u32, |m, &x| m.max(x.to_bits() & 0x7FFF_FFFF));
                if amax_bits > MAX_Q8_AMAX_BITS {
                    let (r, b) = (row_offset + gblk / bpr, gblk % bpr);
                    ensure!(amax_bits < EXP_MASK, "non-finite Q8_0 input at row {r} block {b}");
                    let amax = f32::from_bits(amax_bits);
                    bail!("Q8_0 f16 scale overflow at row {r} block {b}: amax={amax}, d={}", amax / 127.0f32);
                }
                let d = f32::from_bits(amax_bits) / 127.0f32;
                let id = 1.0f32 / d;
                if amax_bits == 0 || !id.is_finite() { zero_uninit(out_blk); continue; }
                let sb = f16::from_f32(d).to_le_bytes();
                out_blk[0].write(sb[0]);
                out_blk[1].write(sb[1]);
                for (q, &x) in out_blk[2..].iter_mut().zip(block) {
                    q.write((x * id).round().clamp(-127.0, 127.0) as i8 as u8);
                }
            }
        }
    }
    Ok(())
}

#[cfg_attr(all(target_arch = "aarch64", target_endian = "little"), allow(dead_code))]
pub(crate) fn decode_chunk_scalar(
    quant: WireDType, src: &[u8], _n_rows: usize, row_width: usize, row_offset: usize, dst: &mut [f32],
) -> anyhow::Result<()> {
    const EXP_MASK: u32 = 0x7F80_0000;
    let elem_offset = row_offset * row_width;
    match quant {
        WireDType::None => unreachable!(),
        WireDType::F32 => {
            let mut bad = 0u32;
            for (out, b) in dst.iter_mut().zip(src.chunks_exact(4)) {
                let bits = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                bad |= ((bits & EXP_MASK) == EXP_MASK) as u32;
                *out = f32::from_bits(bits);
            }
            if bad != 0 { return fail_bad_float_wire(WireDType::F32, src, elem_offset); }
        }
        WireDType::Bf16 => {
            let mut bad = 0u32;
            for (out, b) in dst.iter_mut().zip(src.chunks_exact(2)) {
                let h = u16::from_le_bytes([b[0], b[1]]);
                bad |= ((h & 0x7F80) == 0x7F80) as u32;
                *out = f32::from_bits((h as u32) << 16);
            }
            if bad != 0 { return fail_bad_float_wire(WireDType::Bf16, src, elem_offset); }
        }
        WireDType::F16 => {
            let mut bad = 0u32;
            for (out, b) in dst.iter_mut().zip(src.chunks_exact(2)) {
                let hb = u16::from_le_bytes([b[0], b[1]]);
                bad |= ((hb & 0x7C00) == 0x7C00) as u32;
                *out = f16::from_bits(hb).to_f32();
            }
            if bad != 0 { return fail_bad_float_wire(WireDType::F16, src, elem_offset); }
        }
        WireDType::Q8_0 => {
            let bpr = row_width / Q8_0_BLOCK;
            let mut bad = 0u32;
            for (s_blk, d_blk) in src.chunks_exact(Q8_0_BLOCK_BYTES).zip(dst.chunks_exact_mut(Q8_0_BLOCK)) {
                let sb = u16::from_le_bytes([s_blk[0], s_blk[1]]);
                bad |= ((sb & 0x7C00) == 0x7C00) as u32;
                let scale = f16::from_bits(sb).to_f32();
                for (out, &q) in d_blk.iter_mut().zip(&s_blk[2..]) { *out = (q as i8 as f32) * scale; }
            }
            if bad != 0 {
                for (gblk, s_blk) in src.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
                    let sb = u16::from_le_bytes([s_blk[0], s_blk[1]]);
                    ensure!((sb & 0x7C00) != 0x7C00, "incoming non-finite Q8_0 f16 scale at row {} block {}", row_offset + gblk / bpr, gblk % bpr);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{decode_rows, encode_rows};

    fn encode_scalar_vec(
        quant: WireDType,
        src: &[f32],
        n_rows: usize,
        row_width: usize,
    ) -> anyhow::Result<Vec<u8>> {
        let expected_bytes = quant.encoded_matrix_bytes(n_rows, row_width)?;
        let mut out = Vec::with_capacity(expected_bytes);
        let spare = &mut out.spare_capacity_mut()[..expected_bytes];
        encode_chunk_scalar(quant, src, n_rows, row_width, 0, spare)?;
        // SAFETY: `encode_chunk_scalar` initialized all `expected_bytes` on `Ok(())`.
        unsafe { out.set_len(expected_bytes) };
        Ok(out)
    }

    fn decode_scalar_vec(
        quant: WireDType,
        src: &[u8],
        n_rows: usize,
        row_width: usize,
    ) -> anyhow::Result<Vec<f32>> {
        let mut out = vec![0.0f32; n_rows * row_width];
        decode_chunk_scalar(quant, src, n_rows, row_width, 0, &mut out)?;
        Ok(out)
    }

    #[test]
    fn simd_matches_scalar_bit_exact_across_all_edge_cases() {
        let mut q8_rows: Vec<f32> = Vec::new();
        let mut r0 = [0.0f32; 32];
        r0[0] = 127.0;
        r0[1] = -127.0;
        r0[2] = 0.5;
        r0[3] = -0.5;
        r0[4] = f32::from_bits(0.5f32.to_bits() - 1);
        r0[5] = -f32::from_bits(0.5f32.to_bits() - 1);
        r0[6] = 1.5;
        r0[7] = -1.5;
        r0[8] = 2.5;
        r0[9] = -2.5;
        r0[10] = 126.5;
        r0[11] = -126.5;
        r0[12] = f32::from_bits(126.5f32.to_bits() - 1);
        r0[13] = -f32::from_bits(126.5f32.to_bits() - 1);
        r0[14] = 0.0;
        r0[15] = -0.0;
        for k in 16..32 {
            r0[k] = ((k as f32) - 23.5) * 3.5;
        }
        q8_rows.extend_from_slice(&r0);

        let mut r1 = [0.0f32; 32];
        for slot in &mut r1[16..] {
            *slot = -0.0;
        }
        q8_rows.extend_from_slice(&r1);

        let d_under = 2.0f32.powi(-26);
        let mut r2 = [0.0f32; 32];
        r2[0] = 127.0 * d_under;
        r2[1] = -127.0 * d_under;
        r2[2] = 0.5 * d_under;
        r2[3] = -0.5 * d_under;
        r2[4] = 1.5 * d_under;
        q8_rows.extend_from_slice(&r2);

        let mut r3 = [0.0f32; 32];
        r3[17] = f32::from_bits(1);
        q8_rows.extend_from_slice(&r3);

        let mut r4 = [0.0f32; 32];
        r4[0] = 65504.0 * 127.0;
        r4[1] = -65504.0 * 127.0;
        r4[2] = 65504.0 * 0.5;
        r4[3] = -65504.0 * 0.5;
        r4[4] = 65504.0 * 126.5;
        r4[5] = -65504.0 * 126.5;
        q8_rows.extend_from_slice(&r4);

        let mut r5 = [0.0f32; 32];
        r5[0] = 127.5;
        r5[1] = -127.5;
        r5[2] = 127.49;
        r5[3] = -127.49;
        r5[4] = 0.5019685;
        r5[5] = -0.5019685;
        for k in 6..32 {
            r5[k] = ((k as f32) * 1.37).sin() * 127.49;
        }
        q8_rows.extend_from_slice(&r5);

        // Exhaustive ties-away boundary sweep across every integer k in 0..=126.
        for base in (0..127).step_by(8) {
            let mut rb = [0.0f32; 32];
            rb[0] = 127.0;
            for j in 0..7 {
                let k = (base + j).min(126) as f32;
                let tie = k + 0.5;
                let below = f32::from_bits(tie.to_bits() - 1);
                rb[1 + j * 4] = tie;
                rb[2 + j * 4] = -tie;
                rb[3 + j * 4] = below;
                rb[4 + j * 4] = -below;
            }
            q8_rows.extend_from_slice(&rb);
        }

        let n_rows = q8_rows.len() / 32;
        let mut enc_simd = Vec::new();
        encode_rows(WireDType::Q8_0, &q8_rows, n_rows, 32, &mut enc_simd).unwrap();
        let enc_ref = encode_scalar_vec(WireDType::Q8_0, &q8_rows, n_rows, 32).unwrap();
        assert_eq!(enc_simd, enc_ref, "Q8_0 SIMD encode must match scalar bit-for-bit");

        let mut dec_simd = vec![0.0f32; q8_rows.len()];
        decode_rows(WireDType::Q8_0, &enc_simd, n_rows, 32, &mut dec_simd).unwrap();
        let dec_ref = decode_scalar_vec(WireDType::Q8_0, &enc_ref, n_rows, 32).unwrap();
        for (i, (&a, &b)) in dec_simd.iter().zip(&dec_ref).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "Q8_0 SIMD decode mismatch at {i}");
        }

        let row_w = 37usize;
        let mut float_src = Vec::with_capacity(3 * row_w);
        for i in 0..(3 * row_w) {
            let v = match i {
                0 => 0.0,
                1 => -0.0,
                2 => 0.5,
                3 => -0.5,
                4 => 1.5,
                5 => -1.5,
                6 => 65504.0,
                7 => -65504.0,
                8 => f32::from_bits(0x3F80_8000),
                9 => f32::from_bits(0x3F81_8000),
                10 => f32::from_bits(0x3F80_8001),
                11 => 2.0f32.powi(-25),
                12 => 3.0 * 2.0f32.powi(-25),
                13 => f32::from_bits(1),
                _ => ((i as f32) * 0.73).sin() * 1234.5,
            };
            float_src.push(v);
        }
        for q in [WireDType::F32, WireDType::Bf16, WireDType::F16] {
            let mut enc = Vec::new();
            encode_rows(q, &float_src, 3, row_w, &mut enc).unwrap();
            let enc_sc = encode_scalar_vec(q, &float_src, 3, row_w).unwrap();
            assert_eq!(enc, enc_sc, "{q:?} SIMD encode must match scalar bit-for-bit");

            let mut dec = vec![0.0f32; float_src.len()];
            decode_rows(q, &enc, 3, row_w, &mut dec).unwrap();
            let dec_sc = decode_scalar_vec(q, &enc_sc, 3, row_w).unwrap();
            for (i, (&a, &b)) in dec.iter().zip(&dec_sc).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{q:?} SIMD decode mismatch at {i}");
            }
        }

        for pos in [0usize, 7, 8, 15, 16, 31, 32, 36] {
            let mut v_bf = vec![1.0f32; 37];
            v_bf[pos] = f32::MAX;
            let mut enc = Vec::new();
            assert!(encode_rows(WireDType::Bf16, &v_bf, 1, 37, &mut enc).is_err());
            assert!(enc.is_empty());

            let mut v_f16 = vec![1.0f32; 37];
            v_f16[pos] = 65520.0;
            assert!(encode_rows(WireDType::F16, &v_f16, 1, 37, &mut enc).is_err());
            assert!(enc.is_empty());
        }
    }

    #[test]
    fn parallel_large_matrix_encode_decode_matches_scalar_bit_exact() {
        let n_rows = 520usize;
        let row_width = 1024usize;
        let mut src = Vec::with_capacity(n_rows * row_width);
        for i in 0..(n_rows * row_width) {
            if (i / row_width) % 29 == 0 {
                src.push(0.0);
            } else {
                src.push((((i as f32) * 0.0173).sin() * 42.25) + (((i % 17) as f32) - 8.0) * 0.25);
            }
        }

        for q in [WireDType::Q8_0, WireDType::F32, WireDType::Bf16, WireDType::F16] {
            let mut enc_par = Vec::new();
            encode_rows(q, &src, n_rows, row_width, &mut enc_par).unwrap();
            let enc_sc = encode_scalar_vec(q, &src, n_rows, row_width).unwrap();
            assert_eq!(enc_par, enc_sc, "parallel {q:?} encode mismatch");

            let mut dec_par = vec![0.0f32; src.len()];
            decode_rows(q, &enc_par, n_rows, row_width, &mut dec_par).unwrap();
            let dec_sc = decode_scalar_vec(q, &enc_sc, n_rows, row_width).unwrap();
            assert_eq!(dec_par.len(), dec_sc.len());
            for (i, (&a, &b)) in dec_par.iter().zip(&dec_sc).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "parallel {q:?} decode mismatch at {i}");
            }
        }

        let shared = Arc::new(src.clone());
        std::thread::scope(|sc| {
            let mut handles = Vec::new();
            for _ in 0..4 {
                let s = Arc::clone(&shared);
                handles.push(sc.spawn(move || {
                    let mut enc = Vec::new();
                    encode_rows(WireDType::Q8_0, &s, n_rows, row_width, &mut enc).unwrap();
                    let mut dec = vec![0.0f32; s.len()];
                    decode_rows(WireDType::Q8_0, &enc, n_rows, row_width, &mut dec).unwrap();
                    (enc, dec)
                }));
            }
            let first = handles.remove(0).join().unwrap();
            for h in handles {
                let other = h.join().unwrap();
                assert_eq!(first.0, other.0);
                for (a, b) in first.1.iter().zip(&other.1) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        });

        src[n_rows * row_width - 13] = f32::NAN;
        let mut enc_err = vec![0xAAu8; 16];
        assert!(encode_rows(WireDType::Q8_0, &src, n_rows, row_width, &mut enc_err).is_err());
        assert!(enc_err.is_empty());
    }

    #[test]
    #[ignore]
    fn bench_wire_hotpath_t8_and_t512() {
        use std::hint::black_box;
        use std::time::Instant;

        let configs = [
            ("T=8x2048", 8usize, 2048usize, 1000usize),
            ("T=512x2048", 512usize, 2048usize, 60usize),
            ("T=1024x4096", 1024usize, 4096usize, 20usize),
        ];

        for (label, n_rows, row_width, iters) in configs {
            let n = n_rows * row_width;
            let mut src = Vec::with_capacity(n);
            for i in 0..n {
                src.push(
                    (((i as u32).wrapping_mul(2654435761) >> 8) as f32)
                        * (1.0 / 16_777_216.0)
                        * 64.0
                        - 32.0,
                );
            }
            for q in [WireDType::Q8_0, WireDType::Bf16, WireDType::F16, WireDType::F32] {
                let wire_bytes = q.encoded_matrix_bytes(n_rows, row_width).unwrap();
                let total_bytes = (n * 4 + wire_bytes) as f64;
                let mut enc = Vec::with_capacity(wire_bytes);
                let mut dec = vec![0.0f32; n];

                for _ in 0..5 {
                    encode_rows(q, &src, n_rows, row_width, &mut enc).unwrap();
                    decode_rows(q, &enc, n_rows, row_width, &mut dec).unwrap();
                }

                let mut enc_samples = Vec::with_capacity(iters);
                for _ in 0..iters {
                    let t0 = Instant::now();
                    encode_rows(q, black_box(&src), n_rows, row_width, &mut enc).unwrap();
                    black_box(&enc);
                    enc_samples.push(t0.elapsed().as_secs_f64() * 1e6);
                }
                enc_samples.sort_by(|a, b| a.total_cmp(b));
                let enc_med = enc_samples[iters / 2];
                let enc_min = enc_samples[0];
                let enc_gbps = (total_bytes / 1e9) / (enc_med * 1e-6);

                let mut dec_samples = Vec::with_capacity(iters);
                for _ in 0..iters {
                    let t0 = Instant::now();
                    decode_rows(q, black_box(&enc), n_rows, row_width, &mut dec).unwrap();
                    black_box(&dec);
                    dec_samples.push(t0.elapsed().as_secs_f64() * 1e6);
                }
                dec_samples.sort_by(|a, b| a.total_cmp(b));
                let dec_med = dec_samples[iters / 2];
                let dec_min = dec_samples[0];
                let dec_gbps = (total_bytes / 1e9) / (dec_med * 1e-6);

                eprintln!(
                    "[BENCH {label:>11} {q:?}] enc: med={enc_med:8.2}us (min={enc_min:7.2}us, {enc_gbps:5.2} GB/s) | dec: med={dec_med:8.2}us (min={dec_min:7.2}us, {dec_gbps:5.2} GB/s)"
                );
            }
        }
    }
}
