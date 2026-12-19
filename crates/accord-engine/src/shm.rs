//! `shm://` shared memory slot state machine with release/acquire initialization barrier,
//! terminal `Tainted` quarantine, checked `slot_use_seq`, and sequence-bound reclamation.
//!
//! States: `Uninitialized(0) -> Empty(1) -> Writing(2) -> Ready(3) -> Reading(4) -> Done(5) -> Empty(1)`
//! and terminal `Tainted(6)` (never resurrected by any concurrent transition).

use crate::shm_os::OsShmRegion;
use anyhow::{Context, bail, ensure};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

const SHM_MAGIC: [u8; 8] = *b"ACRDSHM1";
pub const SHM_HEADER_BYTES: usize = 64;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShmSlotState {
    Uninitialized = 0,
    Empty = 1,
    Writing = 2,
    Ready = 3,
    Reading = 4,
    Done = 5,
    Tainted = 6,
    Reclaiming = 7,
}

impl ShmSlotState {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Uninitialized),
            1 => Some(Self::Empty),
            2 => Some(Self::Writing),
            3 => Some(Self::Ready),
            4 => Some(Self::Reading),
            5 => Some(Self::Done),
            6 => Some(Self::Tainted),
            7 => Some(Self::Reclaiming),
            _ => None,
        }
    }
}

#[repr(C, align(64))]
struct ShmSlotHeader {
    magic: [u8; 8],
    plan_epoch: AtomicU64,
    slot_use_seq: AtomicU64,
    state: AtomicU32,
    byte_len: AtomicU32,
    payload_cap: u32,
    _reserved: [u32; 7],
}

const _: () = assert!(std::mem::size_of::<ShmSlotHeader>() == SHM_HEADER_BYTES);

/// Validate and normalize a `shm://<name>` URI into an OS-safe section name.
pub fn parse_shm_uri(uri: &str) -> anyhow::Result<String> {
    let raw = uri
        .strip_prefix("shm://")
        .with_context(|| format!("invalid shm URI {uri:?}: expected 'shm://<name>'"))?;
    ensure!(!raw.is_empty() && raw.len() <= 128, "shm name length must be in 1..=128");
    ensure!(
        raw.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'),
        "shm name {raw:?} contains disallowed characters"
    );
    Ok(raw.to_string())
}

/// Exclusive OS-backed shared memory slot channel enforcing `(plan_epoch, slot_use_seq)`,
/// release/acquire header publication, and terminal `Tainted` semantics.
pub struct ShmSlotChannel {
    region: OsShmRegion,
    payload_cap: usize,
}

// SAFETY: `OsShmRegion` owns a process-wide OS mapping and handle/FD that are safe to transfer
// across threads; header reads/writes after Acquire publication are atomic and payload access is
// serialized by the CAS state machine.
unsafe impl Send for ShmSlotChannel {}
// SAFETY: Shared `&ShmSlotChannel` methods synchronize all mutable header fields atomically and
// enforce exclusive writer/reader payload ownership via the `Empty -> Writing -> Ready -> Reading
// -> Done` CAS transitions without exposing overlapping mutable references.
unsafe impl Sync for ShmSlotChannel {}

impl ShmSlotChannel {
    /// Create a brand-new exclusive `shm://` slot. Rejects existing same-name sections.
    ///
    /// Keeps `state == Uninitialized (0)` while writing immutable fields, then release-publishes
    /// `state = Empty (1)` last so concurrent attachers observe a fully initialized header.
    pub fn create(uri: &str, plan_epoch: u64, payload_cap: usize) -> anyhow::Result<Self> {
        ensure!(payload_cap > 0, "shm payload_cap must be > 0");
        let cap_u32 = u32::try_from(payload_cap).context("shm payload_cap exceeds u32::MAX")?;
        let total_bytes = SHM_HEADER_BYTES
            .checked_add(payload_cap)
            .context("shm total size overflow")?;
        let name = parse_shm_uri(uri)?;
        let region = OsShmRegion::create_exclusive(&name, total_bytes)?;
        ensure!(
            !region.as_ptr().is_null()
                && (region.as_ptr() as usize).is_multiple_of(std::mem::align_of::<ShmSlotHeader>()),
            "shm mapping pointer is null or misaligned for ShmSlotHeader"
        );

        // OS freshly zeroes newly created file mappings (`state == Uninitialized (0)`).
        // Initialize fields via field pointers WITHOUT borrowing `&mut ShmSlotHeader` or
        // non-atomically touching `state`, then release-publish `Empty (1)` LAST!
        // SAFETY: `region` is freshly created, zero-initialized by the OS, mapped for at least
        // `SHM_HEADER_BYTES`, and verified non-null and aligned to `ShmSlotHeader`. Field-pointer
        // writes avoid creating `&mut ShmSlotHeader` while concurrent attachers may poll `state`
        // via `load_state_raw`; the final `Release` store of `Empty` publishes all prior writes.
        unsafe {
            let hdr_ptr = region.as_mut_ptr() as *mut ShmSlotHeader;
            std::ptr::addr_of_mut!((*hdr_ptr).magic).write(SHM_MAGIC);
            std::ptr::addr_of_mut!((*hdr_ptr).payload_cap).write(cap_u32);
            (*std::ptr::addr_of!((*hdr_ptr).plan_epoch)).store(plan_epoch, Ordering::Relaxed);
            (*std::ptr::addr_of!((*hdr_ptr).slot_use_seq)).store(0, Ordering::Relaxed);
            (*std::ptr::addr_of!((*hdr_ptr).byte_len)).store(0, Ordering::Relaxed);
            (*std::ptr::addr_of!((*hdr_ptr).state)).store(ShmSlotState::Empty as u32, Ordering::Release);
        }
        Ok(Self { region, payload_cap })
    }

    /// Attach to an existing `shm://` slot, waiting up to `timeout` for header initialization
    /// publication (`Acquire` load of `state != Uninitialized`) before reading immutable fields.
    pub fn attach(uri: &str, expected_epoch: u64, payload_cap: usize) -> anyhow::Result<Self> {
        Self::attach_with_timeout(uri, expected_epoch, payload_cap, Duration::from_secs(2))
    }

    pub fn attach_with_timeout(
        uri: &str,
        expected_epoch: u64,
        payload_cap: usize,
        timeout: Duration,
    ) -> anyhow::Result<Self> {
        ensure!(payload_cap > 0, "shm payload_cap must be > 0");
        let _ = u32::try_from(payload_cap).context("shm payload_cap exceeds u32::MAX")?;
        let total_bytes = SHM_HEADER_BYTES
            .checked_add(payload_cap)
            .context("shm total size overflow")?;
        let name = parse_shm_uri(uri)?;
        let region = OsShmRegion::open_existing(&name, total_bytes, timeout)?;
        ensure!(
            !region.as_ptr().is_null()
                && (region.as_ptr() as usize).is_multiple_of(std::mem::align_of::<ShmSlotHeader>()),
            "shm mapping pointer is null or misaligned for ShmSlotHeader"
        );
        let ch = Self { region, payload_cap };

        // Acquire-observe non-Uninitialized state via raw field pointer BEFORE forming `&ShmSlotHeader`
        // so we never alias non-atomic `magic`/`payload_cap` fields while `create()` writes them!
        let deadline = Instant::now() + timeout;
        let state = loop {
            let s = ch.load_state_raw();
            if s != ShmSlotState::Uninitialized as u32 {
                break s;
            }
            if Instant::now() >= deadline {
                bail!("timed out waiting for shm header initialization");
            }
            std::thread::yield_now();
        };

        let hdr = ch.header();
        ensure!(hdr.magic == SHM_MAGIC, "invalid shm slot magic");
        let actual_epoch = hdr.plan_epoch.load(Ordering::Acquire);
        ensure!(
            actual_epoch == expected_epoch,
            "shm plan_epoch mismatch: got {actual_epoch}, expected {expected_epoch}"
        );
        ensure!(
            hdr.payload_cap as usize == payload_cap,
            "shm payload_cap mismatch: got {}, expected {payload_cap}",
            hdr.payload_cap
        );
        ensure!(
            state != ShmSlotState::Tainted as u32,
            "cannot attach to tainted shm slot"
        );
        Ok(ch)
    }

    /// On POSIX/Linux, unlink the section name once all participants hold open FDs.
    pub fn unlink_early(&mut self) -> anyhow::Result<()> {
        self.region.unlink_early().context("shm_unlink failed")
    }

    pub fn plan_epoch(&self) -> u64 {
        self.header().plan_epoch.load(Ordering::Acquire)
    }

    pub fn slot_use_seq(&self) -> u64 {
        self.header().slot_use_seq.load(Ordering::Acquire)
    }

    pub fn state(&self) -> Option<ShmSlotState> {
        ShmSlotState::from_u32(self.header().state.load(Ordering::Acquire))
    }

    pub fn payload_cap(&self) -> usize {
        self.payload_cap
    }

    /// Permanently poison this `shm://` slot (`Tainted` is strictly terminal).
    pub fn mark_tainted(&self) {
        self.header()
            .state
            .store(ShmSlotState::Tainted as u32, Ordering::Release);
    }

    /// Producer transition: `Empty -> Writing -> Ready` using CAS at both boundaries so a
    /// concurrent `mark_tainted()` can never be overwritten, failing closed on sequence exhaustion.
    pub fn publish(
        &self,
        expected_epoch: u64,
        payload: &[u8],
        timeout: Duration,
    ) -> anyhow::Result<u64> {
        ensure!(
            payload.len() <= self.payload_cap,
            "shm publish len {} exceeds payload_cap {}",
            payload.len(),
            self.payload_cap
        );
        let hdr = self.header();
        let deadline = Instant::now() + timeout;
        loop {
            ensure!(
                hdr.plan_epoch.load(Ordering::Acquire) == expected_epoch,
                "shm plan_epoch mismatch during publish"
            );
            let cur = hdr.state.load(Ordering::Acquire);
            if cur == ShmSlotState::Tainted as u32 {
                bail!("shm slot is tainted and cannot be reused");
            }
            if cur == ShmSlotState::Empty as u32
                && hdr
                    .state
                    .compare_exchange(
                        ShmSlotState::Empty as u32,
                        ShmSlotState::Writing as u32,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
            {
                break;
            }
            if Instant::now() >= deadline {
                bail!("timed out waiting for shm slot Empty state (cur={cur})");
            }
            std::thread::yield_now();
        }

        let prev_seq = hdr.slot_use_seq.load(Ordering::Acquire);
        let Some(next_seq) = prev_seq.checked_add(1) else {
            self.mark_tainted();
            bail!("shm slot_use_seq exhausted");
        };

        // SAFETY: `self` holds exclusive `Writing` ownership via CAS `Empty -> Writing`,
        // `payload.len() <= self.payload_cap` is verified above, and the mapped payload region
        // (`SHM_HEADER_BYTES..SHM_HEADER_BYTES + self.payload_cap`) is disjoint from `payload`.
        unsafe {
            let dst = self.payload_mut_ptr();
            std::ptr::copy_nonoverlapping(payload.as_ptr(), dst, payload.len());
        }
        hdr.byte_len.store(payload.len() as u32, Ordering::Release);
        hdr.slot_use_seq.store(next_seq, Ordering::Release);

        // Terminal taint guard: CAS Writing -> Ready; fails if tainted concurrently!
        if hdr
            .state
            .compare_exchange(
                ShmSlotState::Writing as u32,
                ShmSlotState::Ready as u32,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            bail!("shm slot was tainted during publish");
        }
        Ok(next_seq)
    }

    /// Consumer transition: `Ready -> Reading -> Done` using CAS at both boundaries.
    pub fn consume(
        &self,
        expected_epoch: u64,
        dst: &mut Vec<u8>,
        timeout: Duration,
    ) -> anyhow::Result<u64> {
        let hdr = self.header();
        let deadline = Instant::now() + timeout;
        loop {
            ensure!(
                hdr.plan_epoch.load(Ordering::Acquire) == expected_epoch,
                "shm plan_epoch mismatch during consume"
            );
            let cur = hdr.state.load(Ordering::Acquire);
            if cur == ShmSlotState::Tainted as u32 {
                bail!("shm slot is tainted");
            }
            if cur == ShmSlotState::Ready as u32
                && hdr
                    .state
                    .compare_exchange(
                        ShmSlotState::Ready as u32,
                        ShmSlotState::Reading as u32,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
            {
                break;
            }
            if Instant::now() >= deadline {
                bail!("timed out waiting for shm slot Ready state (cur={cur})");
            }
            std::thread::yield_now();
        }

        let len = hdr.byte_len.load(Ordering::Acquire) as usize;
        if len > self.payload_cap {
            self.mark_tainted();
            bail!("corrupt shm byte_len {len} > payload_cap {}", self.payload_cap);
        }
        let seq = hdr.slot_use_seq.load(Ordering::Acquire);
        dst.resize(len, 0);
        // SAFETY: `self` holds exclusive `Reading` ownership via CAS `Ready -> Reading`,
        // `len <= self.payload_cap` is verified above, `dst` has length `len`, and the mapped
        // payload region is disjoint from `dst`.
        unsafe {
            let src = self.payload_ptr();
            std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), len);
        }

        // Terminal taint guard: CAS Reading -> Done; fails if tainted concurrently!
        if hdr
            .state
            .compare_exchange(
                ShmSlotState::Reading as u32,
                ShmSlotState::Done as u32,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            bail!("shm slot was tainted during consume");
        }
        Ok(seq)
    }

    /// Producer completion barrier bound to `expected_seq`: claims exclusive `Reclaiming` ownership
    /// (`Done -> Reclaiming`) BEFORE checking `slot_use_seq == expected_seq`, eliminating any ABA
    /// race and preserving terminal `Tainted` on every exit!
    pub fn reclaim_done(
        &self,
        expected_epoch: u64,
        expected_seq: u64,
        timeout: Duration,
    ) -> anyhow::Result<()> {
        let hdr = self.header();
        let deadline = Instant::now() + timeout;
        loop {
            ensure!(
                hdr.plan_epoch.load(Ordering::Acquire) == expected_epoch,
                "shm plan_epoch mismatch during reclaim"
            );
            let cur = hdr.state.load(Ordering::Acquire);
            if cur == ShmSlotState::Tainted as u32 {
                bail!("shm slot is tainted and cannot be reclaimed");
            }
            if cur == ShmSlotState::Done as u32
                && hdr
                    .state
                    .compare_exchange(
                        ShmSlotState::Done as u32,
                        ShmSlotState::Reclaiming as u32,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
            {
                let actual_seq = hdr.slot_use_seq.load(Ordering::Acquire);
                if actual_seq != expected_seq {
                    // Restore Done ONLY if not concurrently tainted!
                    let _ = hdr.state.compare_exchange(
                        ShmSlotState::Reclaiming as u32,
                        ShmSlotState::Done as u32,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    );
                    bail!("stale shm reclaim: slot_use_seq {actual_seq} != expected {expected_seq}");
                }
                if hdr
                    .state
                    .compare_exchange(
                        ShmSlotState::Reclaiming as u32,
                        ShmSlotState::Empty as u32,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_err()
                {
                    bail!("shm slot was tainted during reclaim");
                }
                return Ok(());
            }
            if Instant::now() >= deadline {
                bail!("timed out waiting for shm slot Done state (cur={cur})");
            }
            std::thread::yield_now();
        }
    }

    fn load_state_raw(&self) -> u32 {
        // SAFETY: `self.region` is mapped for at least `SHM_HEADER_BYTES` bytes and verified
        // non-null and aligned to `ShmSlotHeader` at construction. Addressing only the atomic
        // `state` field avoids creating `&ShmSlotHeader` over non-atomic `magic`/`payload_cap`
        // while `create()` may still be initializing them.
        unsafe {
            let hdr_ptr = self.region.as_ptr() as *const ShmSlotHeader;
            let state_ptr = std::ptr::addr_of!((*hdr_ptr).state);
            (*state_ptr).load(Ordering::Acquire)
        }
    }

    fn header(&self) -> &ShmSlotHeader {
        // SAFETY: `self.region` is mapped for at least `SHM_HEADER_BYTES` bytes, verified
        // non-null and aligned to `ShmSlotHeader` on construction, and every caller invokes
        // `header()` only after `state != Uninitialized` has been Release/Acquire published,
        // after which `magic` and `payload_cap` are immutable and all other fields are atomic.
        unsafe { &*(self.region.as_ptr() as *const ShmSlotHeader) }
    }

    // SAFETY: Caller must hold synchronized read access (`Reading` state) and access at most
    // `self.payload_cap` bytes starting from the returned pointer.
    unsafe fn payload_ptr(&self) -> *const u8 {
        // SAFETY: `self.region` is mapped for `SHM_HEADER_BYTES + self.payload_cap` bytes with
        // `payload_cap > 0`, so advancing by `SHM_HEADER_BYTES` stays within the same allocation.
        unsafe { self.region.as_ptr().add(SHM_HEADER_BYTES) }
    }

    // SAFETY: Caller must hold exclusive write access (`Writing` state) and access at most
    // `self.payload_cap` bytes starting from the returned pointer.
    unsafe fn payload_mut_ptr(&self) -> *mut u8 {
        // SAFETY: `self.region` is mapped for `SHM_HEADER_BYTES + self.payload_cap` bytes with
        // `payload_cap > 0`, so advancing by `SHM_HEADER_BYTES` stays within the same allocation.
        unsafe { self.region.as_mut_ptr().add(SHM_HEADER_BYTES) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(any(windows, all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    use std::sync::Arc;
    use std::sync::atomic::AtomicU64;
    #[cfg(any(windows, all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    use std::thread;

    static TEST_SHM_COUNTER: AtomicU64 = AtomicU64::new(1);

    fn unique_uri(tag: &str) -> String {
        let id = TEST_SHM_COUNTER.fetch_add(1, Ordering::Relaxed);
        format!("shm://accord_test_{tag}_{}_{id}", std::process::id())
    }

    #[cfg(any(windows, all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    #[test]
    fn shm_exclusive_create_loopback_and_sequence_bound_reclaim() {
        let uri = unique_uri("loopback");
        let epoch = 42u64;
        let cap = 4096usize;
        let mut prod = ShmSlotChannel::create(&uri, epoch, cap).unwrap();
        assert!(ShmSlotChannel::create(&uri, epoch, cap).is_err());

        let cons = ShmSlotChannel::attach(&uri, epoch, cap).unwrap();
        prod.unlink_early().unwrap();

        let consumer = thread::spawn(move || {
            let mut buf = Vec::new();
            for step in 1u64..=4 {
                let seq = cons.consume(epoch, &mut buf, Duration::from_secs(2)).unwrap();
                assert_eq!(seq, step);
                assert_eq!(buf, format!("slot-payload-{step}").as_bytes());
            }
        });

        for step in 1u64..=4 {
            let msg = format!("slot-payload-{step}");
            let seq = prod.publish(epoch, msg.as_bytes(), Duration::from_secs(2)).unwrap();
            assert_eq!(seq, step);
            // Wrong sequence reclaim must be rejected cleanly without corrupting state (bounded wait).
            if step == 2 {
                let wait_end = Instant::now() + Duration::from_secs(2);
                while prod.state() != Some(ShmSlotState::Done) {
                    assert!(Instant::now() < wait_end, "timed out waiting for Done");
                    thread::yield_now();
                }
                assert!(prod.reclaim_done(epoch, 1, Duration::from_millis(50)).is_err());
                assert_eq!(prod.state(), Some(ShmSlotState::Done));
            }
            prod.reclaim_done(epoch, seq, Duration::from_secs(2)).unwrap();
            assert_eq!(prod.state(), Some(ShmSlotState::Empty));
        }
        consumer.join().unwrap();
    }

    #[cfg(any(windows, all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    #[test]
    fn shm_taint_during_writing_and_reading_is_strictly_terminal() {
        let uri = unique_uri("taint_rw");
        let epoch = 7u64;
        let cap = 64 * 1024;
        let prod = Arc::new(ShmSlotChannel::create(&uri, epoch, cap).unwrap());
        let cons = ShmSlotChannel::attach(&uri, epoch, cap).unwrap();

        // Simulate concurrent taint while producer is in Writing state.
        prod.header().state.store(ShmSlotState::Writing as u32, Ordering::Release);
        prod.mark_tainted();
        assert_eq!(
            prod.header().state.compare_exchange(
                ShmSlotState::Writing as u32,
                ShmSlotState::Ready as u32,
                Ordering::AcqRel,
                Ordering::Acquire,
            ),
            Err(ShmSlotState::Tainted as u32)
        );
        assert!(prod.publish(epoch, b"nope", Duration::from_millis(20)).is_err());
        assert!(cons.consume(epoch, &mut Vec::new(), Duration::from_millis(20)).is_err());

        // Also test live concurrent taint while consumer/producer are active using a barrier.
        let uri2 = unique_uri("taint_live");
        let prod2 = Arc::new(ShmSlotChannel::create(&uri2, epoch, cap).unwrap());
        let cons2 = Arc::new(ShmSlotChannel::attach(&uri2, epoch, cap).unwrap());
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let p_clone = Arc::clone(&prod2);
        let b_clone = Arc::clone(&barrier);
        let tainter = thread::spawn(move || {
            b_clone.wait();
            for _ in 0..5000 {
                if matches!(
                    p_clone.state(),
                    Some(ShmSlotState::Writing | ShmSlotState::Ready | ShmSlotState::Reading)
                ) {
                    p_clone.mark_tainted();
                    return;
                }
                thread::yield_now();
            }
            p_clone.mark_tainted();
        });
        let big = vec![0xABu8; cap];
        let mut saw_taint_err = false;
        let mut rx = Vec::new();
        barrier.wait();
        for i in 0..2000 {
            if i % 32 == 0 {
                thread::yield_now();
            }
            match prod2.publish(epoch, &big, Duration::from_millis(50)) {
                Ok(seq) => {
                    if cons2.consume(epoch, &mut rx, Duration::from_millis(50)).is_err()
                        || prod2.reclaim_done(epoch, seq, Duration::from_millis(50)).is_err()
                    {
                        saw_taint_err = true;
                        break;
                    }
                }
                Err(_) => {
                    saw_taint_err = true;
                    break;
                }
            }
        }
        tainter.join().unwrap();
        assert_eq!(prod2.state(), Some(ShmSlotState::Tainted));
        assert!(
            saw_taint_err || prod2.publish(epoch, &big, Duration::from_millis(50)).is_err(),
            "tainted shm slot must fail publish terminally"
        );
    }

    #[cfg(not(any(windows, all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))))]
    #[test]
    fn shm_create_fails_closed_on_unsupported_target() {
        let uri = unique_uri("unsupported");
        match ShmSlotChannel::create(&uri, 1, 4096) {
            Ok(_) => panic!("shm:// must fail closed on unsupported target"),
            Err(err) => {
                assert!(
                    err.to_string().contains("requires verified Windows or Linux"),
                    "unexpected error: {err:#}"
                );
            }
        }
    }
}
