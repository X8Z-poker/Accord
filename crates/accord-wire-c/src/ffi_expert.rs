//! Unified Expert Fabric C-ABI v4 structs, callback typedefs, and error-buffer helpers
//! matching `include/accord_wire.h`.
//!
//! Role: defines `#[repr(C)]` layout types for `acrd_serve_expert_tcp` and the 6-function
//! `acrd_expert_client_*` C-ABI (`ACRD_CABI_VERSION = 4`).
//! Input: C/C++ caller structs stamped with `(ACRD_CABI_VERSION, sizeof(T))`.
//! Output: validated Rust FFI descriptors and UTF-8-safe NUL-terminated error messages.
//! Invariants: all field layouts match `include/accord_wire.h` byte-for-byte.

use crate::ffi_types::{ACRD_CABI_VERSION, AcrdCabiHeader, MAX_EXTENSIBLE_STRUCT_SIZE};
use std::ffi::{c_char, c_void};

/// Maximum format IDs carried in `AcrdExpertHello::format_ids`.
pub const ACRD_EXPERT_MAX_FORMATS: usize = accord_wire::MAX_EXPERT_HELLO_FORMATS;
/// `ExpertAssignReq::flags` bit 0 (`ACRD_ASSIGN_FLAG_RESET`).
pub const ACRD_ASSIGN_FLAG_RESET: u32 = accord_wire::ASSIGN_FLAG_RESET;
/// `ExpertAssignReq::flags` bit 1 (`ACRD_ASSIGN_FLAG_KEEP_EXISTING`).
pub const ACRD_ASSIGN_FLAG_KEEP_EXISTING: u32 = accord_wire::ASSIGN_FLAG_KEEP_EXISTING;
/// `ExpertAssignReq::flags` bit 2 (`ACRD_ASSIGN_FLAG_HAS_MODEL_HASH`).
pub const ACRD_ASSIGN_FLAG_HAS_MODEL_HASH: u32 = accord_wire::ASSIGN_FLAG_HAS_MODEL_HASH;
/// `ExpertLoadReq::flags` bit 0 (`ACRD_EXPERT_LOAD_FLAG_FINAL`).
pub const ACRD_EXPERT_LOAD_FLAG_FINAL: u32 = accord_wire::EXPERT_LOAD_FLAG_FINAL;

/// `ExpertLayerSpec::flags` activation mask, reserved bits, and binary16 SwiGLU clamp fields.
pub const ACRD_EXPERT_ACT_MASK: u32 = accord_wire::EXPERT_ACT_MASK;
pub const ACRD_EXPERT_ACT_SWIGLU: u32 = accord_wire::EXPERT_ACT_SWIGLU;
pub const ACRD_EXPERT_ACT_GEGLU: u32 = accord_wire::EXPERT_ACT_GEGLU;
pub const ACRD_EXPERT_ACT_RELU2: u32 = accord_wire::EXPERT_ACT_RELU2;
pub const ACRD_EXPERT_ACT_SILU_NO_GATE: u32 = accord_wire::EXPERT_ACT_SILU_NO_GATE;
pub const ACRD_EXPERT_RESERVED_FLAGS_MASK: u32 = accord_wire::EXPERT_RESERVED_FLAGS_MASK;
pub const ACRD_EXPERT_CLAMP_F16_SHIFT: u32 = accord_wire::EXPERT_CLAMP_F16_SHIFT;
pub const ACRD_EXPERT_CLAMP_F16_MASK: u32 = accord_wire::EXPERT_CLAMP_F16_MASK;

/// Default responder peer ID used when `acrd_server_config_t::peer_id` is NULL.
pub(crate) const EXPERT_RESPONDER_ID: &str = "accord-expert-worker";
/// Default initiator peer ID used when `acrd_expert_client_config_t::peer_id` is NULL.
pub(crate) const EXPERT_CLIENT_ID: &str = "accord-expert-client";

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcrdExpertLayerSpec {
    pub gate_format_id: u32,
    pub up_format_id: u32,
    pub down_format_id: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcrdExpertIdPair {
    pub layer_id: u16,
    pub expert_id: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcrdExpertEvalPair {
    pub active_tok_idx: u16,
    pub expert_id: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AcrdExpertLoadItem {
    pub layer_id: u16,
    pub expert_id: u16,
    pub gate_ptr: *const u8,
    pub gate_len: u32,
    pub up_ptr: *const u8,
    pub up_len: u32,
    pub down_ptr: *const u8,
    pub down_len: u32,
    pub extra_ptr: *const u8,
    pub extra_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcrdExpertHello {
    pub abi_version: u32,
    pub struct_size: u32,
    pub server_version: u32,
    pub cpu_threads: u32,
    pub max_ram_bytes: u64,
    pub capabilities: u64,
    pub max_batch_tokens: u32,
    pub n_formats: u16,
    pub reserved0: u16,
    pub format_ids: [u32; ACRD_EXPERT_MAX_FORMATS],
}

impl Default for AcrdExpertHello {
    fn default() -> Self {
        Self {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<Self>() as u32,
            server_version: 0,
            cpu_threads: 0,
            max_ram_bytes: 0,
            capabilities: 0,
            max_batch_tokens: 0,
            n_formats: 0,
            reserved0: 0,
            format_ids: [0u32; ACRD_EXPERT_MAX_FORMATS],
        }
    }
}

pub type OnExpertHelloRawFn =
    unsafe extern "C" fn(ud: *mut c_void, out_hello: *mut AcrdExpertHello) -> i32;
pub type OnExpertHelloFn = Option<OnExpertHelloRawFn>;

pub type OnExpertAssignRawFn = unsafe extern "C" fn(
    ud: *mut c_void,
    plan_epoch: u64,
    n_layers: u32,
    n_experts: u32,
    n_embd: u32,
    ff_dim: u32,
    flags: u32,
    model_hash_32: *const u8,
    layer_specs: *const AcrdExpertLayerSpec,
    n_layer_specs: usize,
    assignments: *const AcrdExpertIdPair,
    n_assignments: usize,
    out_total_assigned: *mut u32,
    out_allocated_bytes: *mut u64,
    out_reused_count: *mut u32,
    out_missing_bitmap: *mut u8,
    missing_bitmap_len: usize,
) -> i32;
pub type OnExpertAssignFn = Option<OnExpertAssignRawFn>;

pub type OnExpertLoadRawFn = unsafe extern "C" fn(
    ud: *mut c_void,
    plan_epoch: u64,
    flags: u32,
    items: *const AcrdExpertLoadItem,
    n_items: usize,
    out_total_loaded: *mut u32,
    out_loaded_bytes: *mut u64,
) -> i32;
pub type OnExpertLoadFn = Option<OnExpertLoadRawFn>;

pub type OnExpertEvalRawFn = unsafe extern "C" fn(
    ud: *mut c_void,
    plan_epoch: u64,
    layer_id: u32,
    n_embd: u32,
    n_active_tokens: u16,
    n_pairs: u16,
    pairs: *const AcrdExpertEvalPair,
    weights_f32: *const f32,
    x_f32: *const f32,
    out_f32: *mut f32,
    out_compute_us: *mut u32,
) -> i32;
pub type OnExpertEvalFn = Option<OnExpertEvalRawFn>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AcrdExpertServerCallbacks {
    pub abi_version: u32,
    pub struct_size: u32,
    pub user_data: *mut c_void,
    pub on_hello: OnExpertHelloFn,
    pub on_assign: OnExpertAssignFn,
    pub on_load: OnExpertLoadFn,
    pub on_eval: OnExpertEvalFn,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AcrdExpertClientConfig {
    pub abi_version: u32,
    pub struct_size: u32,
    pub addr: *const c_char,
    pub peer_id: *const c_char,
    pub expected_responder_id: *const c_char,
    pub secret: *const u8,
    pub secret_len: usize,
    pub secret_file_path: *const c_char,
    pub wire_dtype: u8,
    pub initiator_role: u8,
    pub reserved0: u16,
    pub io_timeout_secs: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AcrdExpertAssignReq {
    pub abi_version: u32,
    pub struct_size: u32,
    pub plan_epoch: u64,
    pub n_layers: u32,
    pub n_experts: u32,
    pub n_embd: u32,
    pub ff_dim: u32,
    pub flags: u32,
    pub has_model_hash: u8,
    pub reserved0: [u8; 3],
    pub model_hash: [u8; 32],
    pub layer_specs: *const AcrdExpertLayerSpec,
    pub n_layer_specs: usize,
    pub assignments: *const AcrdExpertIdPair,
    pub n_assignments: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AcrdExpertAssignRsp {
    pub abi_version: u32,
    pub struct_size: u32,
    pub plan_epoch: u64,
    pub accepted_count: u32,
    pub total_assigned: u32,
    pub allocated_bytes: u64,
    pub reused_count: u32,
    pub reserved0: u32,
    pub out_missing_bitmap: *mut u8,
    pub missing_bitmap_cap: usize,
    pub out_missing_bitmap_len: usize,
}

impl Default for AcrdExpertAssignRsp {
    fn default() -> Self {
        Self {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<Self>() as u32,
            plan_epoch: 0,
            accepted_count: 0,
            total_assigned: 0,
            allocated_bytes: 0,
            reused_count: 0,
            reserved0: 0,
            out_missing_bitmap: std::ptr::null_mut(),
            missing_bitmap_cap: 0,
            out_missing_bitmap_len: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AcrdExpertLoadReq {
    pub abi_version: u32,
    pub struct_size: u32,
    pub plan_epoch: u64,
    pub items: *const AcrdExpertLoadItem,
    pub n_items: usize,
    pub flags: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AcrdExpertLoadRsp {
    pub abi_version: u32,
    pub struct_size: u32,
    pub plan_epoch: u64,
    pub loaded_items: u32,
    pub total_loaded: u32,
    pub loaded_bytes: u64,
}

impl Default for AcrdExpertLoadRsp {
    fn default() -> Self {
        Self {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<Self>() as u32,
            plan_epoch: 0,
            loaded_items: 0,
            total_loaded: 0,
            loaded_bytes: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AcrdExpertEvalReq {
    pub abi_version: u32,
    pub struct_size: u32,
    pub plan_epoch: u64,
    pub layer_id: u32,
    pub n_embd: u32,
    pub n_active_tokens: u16,
    pub n_pairs: u16,
    pub wire_dtype: u8,
    pub eval_flags: u8,
    pub reserved0: u16,
    pub pairs: *const AcrdExpertEvalPair,
    pub weights_f32: *const f32,
    pub x_f32: *const f32,
}

/// Clear caller's optional C error buffer (`err_buf[0] = 0`).
// SAFETY: If `err_buf` is non-null and `err_buf_len > 0`, caller guarantees at least 1 writable byte.
pub(crate) unsafe fn clear_c_err(err_buf: *mut c_char, err_buf_len: usize) {
    if !err_buf.is_null() && err_buf_len > 0 {
        // SAFETY: `err_buf` is non-null and `err_buf_len >= 1`.
        unsafe { *(err_buf as *mut u8) = 0 };
    }
}

/// Write a UTF-8-safe, NUL-terminated error message into caller's optional C error buffer.
// SAFETY: If `err_buf` is non-null and `err_buf_len > 0`, caller guarantees `err_buf_len` writable bytes.
pub(crate) unsafe fn write_c_err(err_buf: *mut c_char, err_buf_len: usize, msg: &str) {
    if err_buf.is_null() || err_buf_len == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let mut end = bytes.len().min(err_buf_len - 1);
    while end > 0 && !msg.is_char_boundary(end) {
        end -= 1;
    }
    // SAFETY: `end < err_buf_len` and caller guarantees `err_buf_len` writable bytes.
    unsafe {
        if end > 0 {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), err_buf as *mut u8, end);
        }
        *(err_buf as *mut u8).add(end) = 0;
    }
}

// Pinned C-ABI v4 baseline sizes (keep unchanged when appending new optional fields).
impl AcrdExpertHello {
    pub(crate) const V4_BASE_SIZE: usize = std::mem::offset_of!(Self, format_ids)
        + std::mem::size_of::<[u32; ACRD_EXPERT_MAX_FORMATS]>();
}
impl AcrdExpertServerCallbacks {
    pub(crate) const V4_BASE_SIZE: usize =
        std::mem::offset_of!(Self, on_eval) + std::mem::size_of::<OnExpertEvalFn>();
}
impl AcrdExpertClientConfig {
    pub(crate) const V4_BASE_SIZE: usize =
        std::mem::offset_of!(Self, io_timeout_secs) + std::mem::size_of::<u32>();
}
impl AcrdExpertAssignReq {
    pub(crate) const V4_BASE_SIZE: usize =
        std::mem::offset_of!(Self, n_assignments) + std::mem::size_of::<usize>();
}
impl AcrdExpertAssignRsp {
    pub(crate) const V4_BASE_SIZE: usize =
        std::mem::offset_of!(Self, out_missing_bitmap_len) + std::mem::size_of::<usize>();
}
impl AcrdExpertLoadReq {
    pub(crate) const V4_BASE_SIZE: usize =
        std::mem::offset_of!(Self, reserved0) + std::mem::size_of::<u32>();
}
impl AcrdExpertLoadRsp {
    pub(crate) const V4_BASE_SIZE: usize =
        std::mem::offset_of!(Self, loaded_bytes) + std::mem::size_of::<u64>();
}
impl AcrdExpertEvalReq {
    pub(crate) const V4_BASE_SIZE: usize =
        std::mem::offset_of!(Self, x_f32) + std::mem::size_of::<*const f32>();
}

macro_rules! assert_extensible_v4_layout {
    ($($ty:ty),+ $(,)?) => {
        const _: () = {
            $(
                assert!(std::mem::offset_of!($ty, abi_version) == 0);
                assert!(std::mem::offset_of!($ty, struct_size) == 4);
                assert!(<$ty>::V4_BASE_SIZE >= std::mem::size_of::<AcrdCabiHeader>());
                assert!(<$ty>::V4_BASE_SIZE <= std::mem::size_of::<$ty>());
                assert!(std::mem::size_of::<$ty>() <= MAX_EXTENSIBLE_STRUCT_SIZE);
            )+
        };
    };
}

const _: () = assert!(std::mem::size_of::<AcrdExpertLayerSpec>() == 16);
const _: () = assert!(std::mem::size_of::<AcrdExpertIdPair>() == 4);
const _: () = assert!(std::mem::size_of::<AcrdExpertEvalPair>() == 4);
const _: () = assert!(std::mem::size_of::<AcrdExpertHello>() == 40 + 256 * 4);
assert_extensible_v4_layout!(
    AcrdExpertHello,
    AcrdExpertServerCallbacks,
    AcrdExpertClientConfig,
    AcrdExpertAssignReq,
    AcrdExpertAssignRsp,
    AcrdExpertLoadReq,
    AcrdExpertLoadRsp,
    AcrdExpertEvalReq,
);
