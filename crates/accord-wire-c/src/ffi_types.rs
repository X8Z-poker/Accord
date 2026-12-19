//! Shared C-ABI v4 structs, extensible header validators, and stage callback typedefs
//! matching `include/accord_wire.h`.
//!
//! Role: defines `#[repr(C)]` FFI layout types (`AcrdServerConfig`, `AcrdStageConfig`,
//! `AcrdStageCallbacks`, activation views) and `(abi_version, struct_size)` extensible readers.
//! Input: C/C++ caller structs stamped with `ACRD_CABI_VERSION` and `sizeof(T)`.
//! Output: validated Rust FFI descriptors with zero-initialized omitted trailing bytes.
//! Invariants: all field layouts match `include/accord_wire.h` byte-for-byte.

use anyhow::ensure;
use std::ffi::{c_char, c_int, c_void};

/// C-ABI binary layout version matching `ACRD_CABI_VERSION` in `include/accord_wire.h`.
pub const ACRD_CABI_VERSION: u32 = 4;

/// C-ABI status code for transport, EOF, timeout, or poisoned-transport errors (`-3`).
pub const ACRD_ERR_TRANSPORT: i32 = -3;

/// Upper bound on accepted extensible C-ABI v4 `struct_size` values.
pub(crate) const MAX_EXTENSIBLE_STRUCT_SIZE: usize = 4096;

/// Common 8-byte header shared by all extensible C-ABI v4 structs.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct AcrdCabiHeader {
    pub abi_version: u32,
    pub struct_size: u32,
}

/// Validate an extensible C-ABI v4 struct header `(abi_version, struct_size)` without reading
/// bytes past the 8-byte header. Returns the validated `struct_size`.
///
/// # Safety
/// Caller must guarantee that if `ptr` is non-null and aligned for `T`, at least its 8-byte
/// `AcrdCabiHeader` prefix is initialized and readable.
pub(crate) unsafe fn validate_extensible_struct_header<T: Copy>(
    ptr: *const T,
    min_size: usize,
    label: &str,
) -> anyhow::Result<usize> {
    ensure!(
        !ptr.is_null() && ptr.is_aligned(),
        "{label} pointer is null or unaligned"
    );
    let known_size = std::mem::size_of::<T>();
    let effective_min = min_size.max(std::mem::size_of::<AcrdCabiHeader>());
    ensure!(
        effective_min <= known_size && known_size <= MAX_EXTENSIBLE_STRUCT_SIZE,
        "{label} invalid extensible size bounds: min={effective_min}, known={known_size}"
    );
    // SAFETY: `ptr` is non-null, aligned for `T` (`align_of::<T>() >= align_of::<AcrdCabiHeader>()`),
    // and starts with `AcrdCabiHeader` at offset 0.
    let hdr = unsafe { std::ptr::read(ptr as *const AcrdCabiHeader) };
    ensure!(
        hdr.abi_version == ACRD_CABI_VERSION,
        "{label} abi_version mismatch: got {}, expected {ACRD_CABI_VERSION}",
        hdr.abi_version
    );
    let got_size = hdr.struct_size as usize;
    ensure!(
        got_size >= effective_min && got_size <= MAX_EXTENSIBLE_STRUCT_SIZE,
        "{label} struct_size {got_size} out of range {effective_min}..={MAX_EXTENSIBLE_STRUCT_SIZE}"
    );
    Ok(got_size)
}

/// Read an extensible C-ABI v4 struct starting with `(abi_version: u32, struct_size: u32)`.
///
/// Validates non-null, alignment, `abi_version == ACRD_CABI_VERSION`, and
/// `min_size <= struct_size <= MAX_EXTENSIBLE_STRUCT_SIZE`. Omitted trailing bytes
/// (`struct_size < size_of::<T>()`) are zero-initialized. Unknown trailing bytes
/// (`struct_size > size_of::<T>()`) must be zero so unsupported extensions are not silently ignored.
///
/// # Safety
/// Caller must guarantee that if `ptr` is non-null and aligned, at least its 8-byte header is
/// readable and, when validated, `struct_size` bytes are initialized and readable.
pub(crate) unsafe fn read_extensible_struct<T: Copy>(
    ptr: *const T,
    min_size: usize,
    label: &str,
) -> anyhow::Result<T> {
    // SAFETY: Preconditions match `validate_extensible_struct_header`.
    let got_size = unsafe { validate_extensible_struct_header(ptr, min_size, label)? };
    let known_size = std::mem::size_of::<T>();
    if got_size > known_size {
        // SAFETY: Caller guarantees `got_size` bytes are initialized and readable; `got_size` is
        // bounded by `MAX_EXTENSIBLE_STRUCT_SIZE`.
        let tail = unsafe {
            std::slice::from_raw_parts((ptr as *const u8).add(known_size), got_size - known_size)
        };
        ensure!(
            tail.iter().all(|&b| b == 0),
            "{label} has non-zero trailing bytes in unsupported extension range \
             {known_size}..{got_size}"
        );
    }
    let copy_len = got_size.min(known_size);
    let mut out = std::mem::MaybeUninit::<T>::zeroed();
    // SAFETY: `ptr` has at least `copy_len` readable bytes (`copy_len <= size_of::<T>()`);
    // omitted trailing bytes remain zero-initialized.
    unsafe {
        std::ptr::copy_nonoverlapping(ptr as *const u8, out.as_mut_ptr() as *mut u8, copy_len);
        Ok(out.assume_init())
    }
}

/// Validate a caller-stamped output struct header and copy `min(struct_size, size_of::<T>())`
/// bytes from `value`, zero-filling any trailing bytes beyond `size_of::<T>()`.
///
/// # Safety
/// Caller must guarantee that if `dst` is non-null and aligned, its 8-byte header is initialized
/// and readable and, when validated, `struct_size` bytes are writable.
pub(crate) unsafe fn write_extensible_struct<T: Copy>(
    dst: *mut T,
    mut value: T,
    min_size: usize,
    label: &str,
) -> anyhow::Result<()> {
    // SAFETY: Caller guarantees the 8-byte header is initialized and readable.
    let got_size = unsafe { validate_extensible_struct_header(dst as *const T, min_size, label)? };
    let known_size = std::mem::size_of::<T>();
    // Preserve caller-stamped `(abi_version, struct_size)` before copying back.
    let hdr_out = AcrdCabiHeader {
        abi_version: ACRD_CABI_VERSION,
        struct_size: got_size as u32,
    };
    let copy_len = got_size.min(known_size);
    // SAFETY: `value` starts with `AcrdCabiHeader` at offset 0 (`copy_len >= size_of::<AcrdCabiHeader>()`),
    // and caller guarantees `got_size` bytes at `dst` are writable.
    unsafe {
        std::ptr::write(&mut value as *mut T as *mut AcrdCabiHeader, hdr_out);
        std::ptr::copy_nonoverlapping(&value as *const T as *const u8, dst as *mut u8, copy_len);
        if got_size > known_size {
            std::ptr::write_bytes((dst as *mut u8).add(known_size), 0, got_size - known_size);
        }
    }
    Ok(())
}

pub type OnListeningFn = Option<unsafe extern "C" fn(ctx: *mut c_void, bound_port: u16)>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AcrdServerConfig {
    pub abi_version: u32,
    pub struct_size: u32,
    pub listen_addr: *const c_char,
    pub peer_id: *const c_char,
    pub allowed_initiator_id: *const c_char,
    pub secret: *const u8,
    pub secret_len: usize,
    pub secret_file_path: *const c_char,
    pub io_timeout_secs: u32,
    pub reserved0: u32,
    pub on_listening: OnListeningFn,
    pub on_listening_ctx: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AcrdStageConfig {
    pub abi_version: u32,
    pub struct_size: u32,
    pub stage_id: u16,
    pub role: u8,
    pub wire_quant: u8,
    pub max_slots: u16,
    pub reserved0: u16,
    pub first_layer: u32,
    pub end_layer: u32,
    pub hidden_dim: u32,
    pub hc_n: u32,
    pub max_chunk: u32,
    pub max_window: u32,
    pub plan_epoch: u64,
    pub capabilities: u64,
    pub manifest_id: [u8; 32],
    pub slice_sha256: [u8; 32],
    pub owned_tap_layers: *const u32,
    pub n_owned_taps: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AcrdTapView {
    pub layer_id: u32,
    pub tap_order: u8,
    pub _pad0: u8,
    pub owner_stage_id: u16,
    pub tap_width: u32,
    pub n_rows: u32,
    pub data_f32: *const f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AcrdTapOut {
    pub layer_id: u32,
    pub tap_order: u8,
    pub _pad0: u8,
    pub _pad1: u16,
    pub tap_width: u32,
    pub n_rows: u32,
    pub data_f32: *const f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AcrdForwardView {
    pub req_id: u64,
    pub position: u32,
    pub slot_id: u16,
    pub op_flags: u8,
    pub is_prefill: u8,
    pub rollback_tokens: u32,
    pub n_tokens: u32,
    pub row_width: u32,
    pub token_ids: *const u32,
    pub hidden_in_f32: *const f32,
    pub remote_taps: *const AcrdTapView,
    pub n_remote_taps: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AcrdSamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
    pub repeat_penalty: f32,
    pub seed: u64,
    pub top_logprobs: u8,
    pub recent_tokens: *const u32,
    pub n_recent: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AcrdEmittedToken {
    pub token_id: u32,
    pub item_flags: u8,
    pub piece_utf8: *const u8,
    pub piece_len: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AcrdOutputStepResult {
    pub new_committed_pos: u32,
    pub accepted_count: u32,
    pub upstream_rollback_tokens: u32,
    pub emitted: *const AcrdEmittedToken,
    pub emitted_count: usize,
    pub next_window_tokens: *const u32,
    pub next_window_len: usize,
}

pub type OnForwardFn = Option<
    unsafe extern "C" fn(
        ctx: *mut c_void,
        req: *const AcrdForwardView,
        out_hidden_f32: *mut f32,
        out_hidden_cap: usize,
        out_rows: *mut u32,
        out_new_pos: *mut u32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int,
>;

pub type OnStageOutputStepFn = Option<
    unsafe extern "C" fn(
        ctx: *mut c_void,
        req: *const AcrdForwardView,
        sampling: *const AcrdSamplingParams,
        max_draft_tokens: u32,
        out_res: *mut AcrdOutputStepResult,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int,
>;

pub type OnFinalizeTurnFn = Option<
    unsafe extern "C" fn(
        ctx: *mut c_void,
        slot_id: u16,
        expected_pos: u32,
        pending_token: u32,
        pending_hidden_f32: *const f32,
        out_hidden_f32: *mut f32,
        out_hidden_cap: usize,
        out_flushed: *mut u8,
        out_final_pos: *mut u32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int,
>;

pub type OnResetFn = Option<
    unsafe extern "C" fn(
        ctx: *mut c_void,
        slot_id: u16,
        clear_snaps: u8,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int,
>;

pub type OnSaveStateFn = Option<
    unsafe extern "C" fn(
        ctx: *mut c_void,
        slot_id: u16,
        snap_id: u64,
        prefix_hash: *const u8,
        ram_budget_bytes: u64,
        out_used_bytes: *mut u64,
        out_saved: *mut u8,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int,
>;

pub type OnRestoreStateFn = Option<
    unsafe extern "C" fn(
        ctx: *mut c_void,
        slot_id: u16,
        snap_id: u64,
        expected_prefix_hash: *const u8,
        out_pos: *mut u32,
        out_restored: *mut u8,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int,
>;

pub type OnChatPrepareJsonFn = Option<
    unsafe extern "C" fn(
        ctx: *mut c_void,
        req_json_utf8: *const c_char,
        req_len: usize,
        rsp_json_buf: *mut c_char,
        rsp_cap: usize,
        out_rsp_len: *mut usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int,
>;

pub type OnCollectTapsFn = Option<
    unsafe extern "C" fn(
        ctx: *mut c_void,
        req: *const AcrdForwardView,
        out_taps: *mut *const AcrdTapOut,
        out_n_taps: *mut usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int,
>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AcrdStageCallbacks {
    pub abi_version: u32,
    pub struct_size: u32,
    pub user_ctx: *mut c_void,
    pub on_listening: OnListeningFn,
    pub on_forward: OnForwardFn,
    pub on_stage_output_step: OnStageOutputStepFn,
    pub on_finalize_turn: OnFinalizeTurnFn,
    pub on_reset: OnResetFn,
    pub on_save_state: OnSaveStateFn,
    pub on_restore_state: OnRestoreStateFn,
    pub on_chat_prepare_json: OnChatPrepareJsonFn,
    pub on_collect_taps: OnCollectTapsFn,
}

// Pinned C-ABI v4 baseline sizes (keep unchanged when appending new optional fields).
impl AcrdServerConfig {
    pub(crate) const V4_BASE_SIZE: usize =
        std::mem::offset_of!(Self, on_listening_ctx) + std::mem::size_of::<*mut c_void>();
}
impl AcrdStageConfig {
    pub(crate) const V4_BASE_SIZE: usize =
        std::mem::offset_of!(Self, n_owned_taps) + std::mem::size_of::<usize>();
}
impl AcrdStageCallbacks {
    pub(crate) const V4_BASE_SIZE: usize =
        std::mem::offset_of!(Self, on_collect_taps) + std::mem::size_of::<OnCollectTapsFn>();
}

const _: () = {
    assert!(std::mem::offset_of!(AcrdServerConfig, abi_version) == 0);
    assert!(std::mem::offset_of!(AcrdServerConfig, struct_size) == 4);
    assert!(AcrdServerConfig::V4_BASE_SIZE >= std::mem::size_of::<AcrdCabiHeader>());
    assert!(AcrdServerConfig::V4_BASE_SIZE <= std::mem::size_of::<AcrdServerConfig>());
    assert!(std::mem::size_of::<AcrdServerConfig>() <= MAX_EXTENSIBLE_STRUCT_SIZE);

    assert!(std::mem::offset_of!(AcrdStageConfig, abi_version) == 0);
    assert!(std::mem::offset_of!(AcrdStageConfig, struct_size) == 4);
    assert!(AcrdStageConfig::V4_BASE_SIZE >= std::mem::size_of::<AcrdCabiHeader>());
    assert!(AcrdStageConfig::V4_BASE_SIZE <= std::mem::size_of::<AcrdStageConfig>());
    assert!(std::mem::size_of::<AcrdStageConfig>() <= MAX_EXTENSIBLE_STRUCT_SIZE);

    assert!(std::mem::offset_of!(AcrdStageCallbacks, abi_version) == 0);
    assert!(std::mem::offset_of!(AcrdStageCallbacks, struct_size) == 4);
    assert!(AcrdStageCallbacks::V4_BASE_SIZE >= std::mem::size_of::<AcrdCabiHeader>());
    assert!(AcrdStageCallbacks::V4_BASE_SIZE <= std::mem::size_of::<AcrdStageCallbacks>());
    assert!(std::mem::size_of::<AcrdStageCallbacks>() <= MAX_EXTENSIBLE_STRUCT_SIZE);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct SampleV2 {
        abi_version: u32,
        struct_size: u32,
        required: u64,
        optional: u64,
    }

    const SAMPLE_V1_MIN: usize =
        std::mem::offset_of!(SampleV2, required) + std::mem::size_of::<u64>();

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SampleV3 {
        base: SampleV2,
        extra: [u8; 16],
    }

    #[test]
    fn read_rejects_null_unaligned_bad_version_and_out_of_range() {
        assert!(unsafe { read_extensible_struct::<SampleV2>(std::ptr::null(), SAMPLE_V1_MIN, "s") }.is_err());

        let mut raw = [0u64; 6];
        let unaligned = unsafe { (raw.as_mut_ptr() as *const u8).add(1) as *const SampleV2 };
        assert!(unsafe { read_extensible_struct(unaligned, SAMPLE_V1_MIN, "s") }.is_err());

        let bad_ver = SampleV2 {
            abi_version: ACRD_CABI_VERSION - 1,
            struct_size: std::mem::size_of::<SampleV2>() as u32,
            required: 1,
            optional: 2,
        };
        assert!(unsafe { read_extensible_struct(&bad_ver, SAMPLE_V1_MIN, "s") }.is_err());

        let too_small = SampleV2 {
            abi_version: ACRD_CABI_VERSION,
            struct_size: (SAMPLE_V1_MIN - 1) as u32,
            required: 1,
            optional: 2,
        };
        assert!(unsafe { read_extensible_struct(&too_small, SAMPLE_V1_MIN, "s") }.is_err());

        let too_large = SampleV2 {
            abi_version: ACRD_CABI_VERSION,
            struct_size: (MAX_EXTENSIBLE_STRUCT_SIZE + 1) as u32,
            required: 1,
            optional: 2,
        };
        assert!(unsafe { read_extensible_struct(&too_large, SAMPLE_V1_MIN, "s") }.is_err());
    }

    #[test]
    fn read_handles_partial_exact_and_forward_compat_sizes() {
        let partial = SampleV2 {
            abi_version: ACRD_CABI_VERSION,
            struct_size: SAMPLE_V1_MIN as u32,
            required: 0x1122_3344_5566_7788,
            optional: 0xDEAD_BEEF,
        };
        let got_partial = unsafe { read_extensible_struct(&partial, SAMPLE_V1_MIN, "s").unwrap() };
        assert_eq!(got_partial.required, 0x1122_3344_5566_7788);
        assert_eq!(got_partial.optional, 0);

        let exact = SampleV2 {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<SampleV2>() as u32,
            required: 42,
            optional: 99,
        };
        assert_eq!(
            unsafe { read_extensible_struct(&exact, SAMPLE_V1_MIN, "s").unwrap() },
            exact
        );

        let ext_zero = SampleV3 {
            base: SampleV2 {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<SampleV3>() as u32,
                required: 7,
                optional: 11,
            },
            extra: [0u8; 16],
        };
        let got_ext = unsafe {
            read_extensible_struct(&ext_zero as *const SampleV3 as *const SampleV2, SAMPLE_V1_MIN, "s")
                .unwrap()
        };
        assert_eq!(got_ext.required, 7);
        assert_eq!(got_ext.optional, 11);

        let mut ext_nonzero = ext_zero;
        ext_nonzero.extra[15] = 1;
        assert!(
            unsafe {
                read_extensible_struct(
                    &ext_nonzero as *const SampleV3 as *const SampleV2,
                    SAMPLE_V1_MIN,
                    "s",
                )
            }
            .is_err()
        );
    }

    #[test]
    fn write_handles_partial_exact_and_zeroes_forward_compat_tail() {
        let payload = SampleV2 {
            abi_version: 0,
            struct_size: 0,
            required: 0xAA,
            optional: 0xBB,
        };

        let mut too_small = SampleV2 {
            abi_version: ACRD_CABI_VERSION,
            struct_size: (SAMPLE_V1_MIN - 1) as u32,
            required: 0,
            optional: 0,
        };
        assert!(unsafe { write_extensible_struct(&mut too_small, payload, SAMPLE_V1_MIN, "s") }.is_err());

        let mut partial = SampleV2 {
            abi_version: ACRD_CABI_VERSION,
            struct_size: SAMPLE_V1_MIN as u32,
            required: 0,
            optional: 0xCAFE,
        };
        unsafe { write_extensible_struct(&mut partial, payload, SAMPLE_V1_MIN, "s").unwrap() };
        assert_eq!(partial.abi_version, ACRD_CABI_VERSION);
        assert_eq!(partial.struct_size, SAMPLE_V1_MIN as u32);
        assert_eq!(partial.required, 0xAA);
        assert_eq!(partial.optional, 0xCAFE);

        let mut exact = SampleV2 {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<SampleV2>() as u32,
            required: 0,
            optional: 0,
        };
        unsafe { write_extensible_struct(&mut exact, payload, SAMPLE_V1_MIN, "s").unwrap() };
        assert_eq!(exact.required, 0xAA);
        assert_eq!(exact.optional, 0xBB);

        let mut ext = SampleV3 {
            base: SampleV2 {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<SampleV3>() as u32,
                required: 0,
                optional: 0,
            },
            extra: [0xFFu8; 16],
        };
        // Header pre-validation must accept unzeroed output tails without inspecting them.
        assert_eq!(
            unsafe {
                validate_extensible_struct_header(
                    &ext as *const SampleV3 as *const SampleV2,
                    SAMPLE_V1_MIN,
                    "s",
                )
                .unwrap()
            },
            std::mem::size_of::<SampleV3>()
        );
        unsafe {
            write_extensible_struct(
                &mut ext as *mut SampleV3 as *mut SampleV2,
                payload,
                SAMPLE_V1_MIN,
                "s",
            )
            .unwrap();
        }
        assert_eq!(ext.base.abi_version, ACRD_CABI_VERSION);
        assert_eq!(ext.base.struct_size, std::mem::size_of::<SampleV3>() as u32);
        assert_eq!(ext.base.required, 0xAA);
        assert_eq!(ext.base.optional, 0xBB);
        assert_eq!(ext.extra, [0u8; 16]);
    }
}
