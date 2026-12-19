#pragma once
/*
 * Accord ACRD 0.6.0 Unified C-ABI Header (`accord-wire-c`, MIT License)
 *
 * Exports exactly 9 symbols (`ACRD_CABI_VERSION = 4`):
 *   1. acrd_cabi_version
 *   2. acrd_serve_stage_tcp
 *   3. acrd_serve_expert_tcp
 *   4. acrd_expert_client_connect
 *   5. acrd_expert_client_destroy
 *   6. acrd_expert_client_assign
 *   7. acrd_expert_client_load
 *   8. acrd_expert_client_eval_begin
 *   9. acrd_expert_client_eval_finish
 *
 * All wire framing, 1-RTT mutual HMAC-SHA256 authentication, pre-allocation
 * FrameBounds defense, 64-byte zero-padding verification, and Q8_0/BF16/F16/F32
 * row codecs are handled by Rust `accord-wire`.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* C-ABI binary layout version. Every versioned struct starts with (abi_version, struct_size). */
#define ACRD_CABI_VERSION       4u
#define ACRD_EXPERT_MAX_FORMATS 256u

/* C-ABI status codes: 0 = ok, -1 = invalid args / protocol / remote error, -2 = panic.
 * -3 indicates a transport, EOF, timeout, or poisoned-transport error (safe to reconnect). */
#define ACRD_ERR_TRANSPORT      (-3)

/* StageRole values */
#define ACRD_ROLE_HOST  0u
#define ACRD_ROLE_HEAD  1u
#define ACRD_ROLE_STAGE 2u
#define ACRD_ROLE_TAIL  3u

/* WireDType values */
#define ACRD_DTYPE_NONE 0u
#define ACRD_DTYPE_F32  1u
#define ACRD_DTYPE_BF16 2u
#define ACRD_DTYPE_F16  3u
#define ACRD_DTYPE_Q8_0 4u

/* OpHeader::op_flags bits */
#define ACRD_OP_FLAG_TAIL_REDUCE   0x01u
#define ACRD_OP_FLAG_PARK          0x02u
#define ACRD_OP_FLAG_CLEAR_SNAPS   0x04u
#define ACRD_OP_FLAG_FLUSHED       0x08u
#define ACRD_OP_FLAG_NO_HIDDEN_OUT 0x10u
#define ACRD_OP_FLAG_PREFILL_FINAL 0x20u

/* ReadyAck / ExpertHello capabilities bits (bit 0 is reserved / unassigned in ACRD 0.6.0) */
#define ACRD_CAP_IN_PLACE_HEAD_EMBED (1ull << 1)
#define ACRD_CAP_MULTI_SLOT          (1ull << 2)
#define ACRD_CAP_TOKENIZER           (1ull << 3)
#define ACRD_CAP_OUTPUT_HEAD         (1ull << 4)
#define ACRD_CAP_NATIVE_DRAFT        (1ull << 5)
#define ACRD_CAP_STAGE_OUTPUT_STEP   (1ull << 6)
#define ACRD_CAP_VIRTUAL_SLICE       (1ull << 7)
#define ACRD_CAP_NO_HIDDEN_OUT       (1ull << 8)
#define ACRD_CAP_EXPERT_FABRIC       (1ull << 9)
#define ACRD_CAP_EXPERT_SWIGLU_CLAMP (1ull << 10)

/* Token item flags */
#define ACRD_TOKEN_FLAG_EOS  0x01u
#define ACRD_TOKEN_FLAG_STOP 0x02u

/* ResetSession all-slots sentinel */
#define ACRD_RESET_ALL_SLOTS 0xFFFFu

/* ExpertAssign flags */
#define ACRD_ASSIGN_FLAG_RESET          0x01u
#define ACRD_ASSIGN_FLAG_KEEP_EXISTING  0x02u
#define ACRD_ASSIGN_FLAG_HAS_MODEL_HASH 0x04u

/* ExpertLoad flags */
#define ACRD_EXPERT_LOAD_FLAG_FINAL     0x01u

/* ExpertLayerSpec::flags layout (32-bit LE):
 *   bits [3:0]   : act_type (0..=3)
 *   bits [15:4]  : reserved (MUST be 0)
 *   bits [31:16] : IEEE-754 binary16 positive finite SwiGLU clamp limit L
 *                  (0x0000 = unclamped / +INF; non-zero requires SwiGLU and 0x0001..=0x7BFF)
 */
#define ACRD_EXPERT_ACT_MASK            0x0Fu
#define ACRD_EXPERT_ACT_SWIGLU          0x00u /* 0: SwiGLU, silu(gate) * up */
#define ACRD_EXPERT_ACT_GEGLU           0x01u /* 1: GeGLU, gelu(gate) * up */
#define ACRD_EXPERT_ACT_RELU2           0x02u /* 2: ReGLU, relu(gate) * up */
#define ACRD_EXPERT_ACT_SILU_NO_GATE    0x03u /* 3: SiLU_NoGate, silu(gate) with up_len == 0 */
#define ACRD_EXPERT_RESERVED_FLAGS_MASK 0x0000FFF0u
#define ACRD_EXPERT_CLAMP_F16_SHIFT     16u
#define ACRD_EXPERT_CLAMP_F16_MASK      0xFFFF0000u

/* =========================================================================
 * Shared TCP Server Configuration (Stage & Expert Servers)
 * ========================================================================= */

typedef void (*acrd_on_listening_fn)(void* ctx, uint16_t bound_port);

typedef struct acrd_server_config_t {
    uint32_t             abi_version;          /* MUST equal ACRD_CABI_VERSION */
    uint32_t             struct_size;          /* sizeof(acrd_server_config_t) */
    const char*          listen_addr;          /* e.g. "0.0.0.0:30552" or "127.0.0.1:0" */
    const char*          peer_id;              /* Responder peer ID (required on stage; NULL -> "accord-expert-worker" on expert) */
    const char*          allowed_initiator_id; /* Optional: NULL = allow any initiator ID */
    const uint8_t*       secret;               /* Optional raw secret bytes (32..=128 B); if NULL, load 64-hex from file/env */
    size_t               secret_len;           /* 32..=128 when secret != NULL; 0 when secret == NULL */
    const char*          secret_file_path;     /* Optional 64-hex secret file (0600 on Unix); NULL -> ACCORD_EDGE_SECRET_FILE / ACCORD_CLUSTER_SECRET */
    uint32_t             io_timeout_secs;      /* 0 -> default (600s stage, 300s expert) */
    uint32_t             reserved0;            /* MUST be 0 */
    acrd_on_listening_fn on_listening;         /* Optional: called once after TCP bind succeeds */
    void*                on_listening_ctx;     /* Passed to on_listening */
} acrd_server_config_t;

/* =========================================================================
 * Stage Server Types & Entry Point
 * ========================================================================= */

typedef struct acrd_stage_config_t {
    uint32_t        abi_version;      /* MUST equal ACRD_CABI_VERSION */
    uint32_t        struct_size;      /* sizeof(acrd_stage_config_t) */
    uint16_t        stage_id;
    uint8_t         role;             /* ACRD_ROLE_HEAD / STAGE / TAIL */
    uint8_t         wire_quant;       /* ACRD_DTYPE_F32 / BF16 / F16 / Q8_0 */
    uint16_t        max_slots;        /* >= 1 */
    uint16_t        reserved0;        /* MUST be 0 */
    uint32_t        first_layer;
    uint32_t        end_layer;
    uint32_t        hidden_dim;
    uint32_t        hc_n;             /* >= 1 */
    uint32_t        max_chunk;        /* >= 1 */
    uint32_t        max_window;       /* >= 1 */
    uint64_t        plan_epoch;
    uint64_t        capabilities;     /* Bitmask of ACRD_CAP_* */
    uint8_t         manifest_id[32];
    uint8_t         slice_sha256[32];
    const uint32_t* owned_tap_layers; /* May be NULL if n_owned_taps == 0 */
    size_t          n_owned_taps;
} acrd_stage_config_t;

typedef struct acrd_tap_view_t {
    uint32_t     layer_id;
    uint8_t      tap_order;
    uint8_t      _pad0;
    uint16_t     owner_stage_id;
    uint32_t     tap_width;
    uint32_t     n_rows;
    const float* data_f32; /* [n_rows * tap_width] decoded f32, valid for duration of callback */
} acrd_tap_view_t;

typedef struct acrd_tap_out_t {
    uint32_t     layer_id;
    uint8_t      tap_order;
    uint8_t      _pad0;
    uint16_t     _pad1;
    uint32_t     tap_width;
    uint32_t     n_rows;
    const float* data_f32; /* Engine-owned [n_rows * tap_width], valid until next callback */
} acrd_tap_out_t;

typedef struct acrd_forward_view_t {
    uint64_t               req_id;
    uint32_t               position;
    uint16_t               slot_id;
    uint8_t                op_flags;
    uint8_t                is_prefill;
    uint32_t               rollback_tokens;
    uint32_t               n_tokens;
    uint32_t               row_width;
    const uint32_t*        token_ids;
    const float*           hidden_in_f32;
    const acrd_tap_view_t* remote_taps;
    size_t                 n_remote_taps;
} acrd_forward_view_t;

typedef struct acrd_sampling_params_t {
    float           temperature;
    float           top_p;
    float           min_p;
    uint32_t        top_k;
    float           repeat_penalty;
    uint64_t        seed;
    uint8_t         top_logprobs;
    const uint32_t* recent_tokens;
    size_t          n_recent;
} acrd_sampling_params_t;

typedef struct acrd_emitted_token_t {
    uint32_t       token_id;
    uint8_t        item_flags; /* ACRD_TOKEN_FLAG_EOS | ACRD_TOKEN_FLAG_STOP */
    const uint8_t* piece_utf8; /* Engine-owned, valid until next callback on user_ctx */
    size_t         piece_len;
} acrd_emitted_token_t;

typedef struct acrd_output_step_result_t {
    uint32_t                    new_committed_pos;
    uint32_t                    accepted_count;
    uint32_t                    upstream_rollback_tokens;
    const acrd_emitted_token_t* emitted;            /* Engine-owned array [emitted_count] */
    size_t                      emitted_count;
    const uint32_t*             next_window_tokens; /* Engine-owned array [next_window_len] */
    size_t                      next_window_len;
} acrd_output_step_result_t;

typedef struct acrd_stage_callbacks_t {
    uint32_t abi_version; /* MUST equal ACRD_CABI_VERSION */
    uint32_t struct_size; /* sizeof(acrd_stage_callbacks_t) */
    void*    user_ctx;

    /* Optional fallback when srv_cfg->on_listening is NULL. */
    void (*on_listening)(void* ctx, uint16_t bound_port);

    int (*on_forward)(
        void* ctx,
        const acrd_forward_view_t* req,
        float* out_hidden_f32,
        size_t out_hidden_cap,
        uint32_t* out_rows,
        uint32_t* out_new_pos,
        char* err_buf, size_t err_cap);

    int (*on_stage_output_step)(
        void* ctx,
        const acrd_forward_view_t* req,
        const acrd_sampling_params_t* sampling,
        uint32_t max_draft_tokens,
        acrd_output_step_result_t* out_res,
        char* err_buf, size_t err_cap);

    int (*on_finalize_turn)(
        void* ctx,
        uint16_t slot_id,
        uint32_t expected_pos,
        uint32_t pending_token,
        const float* pending_hidden_f32,
        float* out_hidden_f32,
        size_t out_hidden_cap,
        uint8_t* out_flushed,
        uint32_t* out_final_pos,
        char* err_buf, size_t err_cap);

    int (*on_reset)(
        void* ctx,
        uint16_t slot_id,
        uint8_t clear_snaps,
        char* err_buf, size_t err_cap);

    int (*on_save_state)(
        void* ctx,
        uint16_t slot_id,
        uint64_t snap_id,
        const uint8_t prefix_hash[32],
        uint64_t ram_budget_bytes,
        uint64_t* out_used_bytes,
        uint8_t* out_saved,
        char* err_buf, size_t err_cap);

    int (*on_restore_state)(
        void* ctx,
        uint16_t slot_id,
        uint64_t snap_id,
        const uint8_t expected_prefix_hash[32],
        uint32_t* out_pos,
        uint8_t* out_restored,
        char* err_buf, size_t err_cap);

    int (*on_chat_prepare_json)(
        void* ctx,
        const char* req_json_utf8, size_t req_len,
        char* rsp_json_buf, size_t rsp_cap, size_t* out_rsp_len,
        char* err_buf, size_t err_cap);

    int (*on_collect_taps)(
        void* ctx,
        const acrd_forward_view_t* req,
        const acrd_tap_out_t** out_taps,
        size_t* out_n_taps,
        char* err_buf, size_t err_cap);
} acrd_stage_callbacks_t;

/* =========================================================================
 * Expert Fabric Types (op = 24..=27, unified weighted-reduce contract)
 * ========================================================================= */

typedef struct acrd_expert_layer_spec_t {
    uint32_t gate_format_id;
    uint32_t up_format_id;
    uint32_t down_format_id;
    uint32_t flags; /* [3:0] act_type (0..=3); [15:4] reserved (0); [31:16] binary16 SwiGLU clamp (0 = unclamped) */
} acrd_expert_layer_spec_t;

typedef struct acrd_expert_id_pair_t {
    uint16_t layer_id;
    uint16_t expert_id;
} acrd_expert_id_pair_t;

typedef struct acrd_expert_eval_pair_t {
    uint16_t active_tok_idx;
    uint16_t expert_id;
} acrd_expert_eval_pair_t;

typedef struct acrd_expert_load_item_t {
    uint16_t       layer_id;
    uint16_t       expert_id;
    const uint8_t* gate_ptr;
    uint32_t       gate_len;
    const uint8_t* up_ptr;
    uint32_t       up_len;
    const uint8_t* down_ptr;
    uint32_t       down_len;
    const uint8_t* extra_ptr; /* NULL when extra_len == 0 */
    uint32_t       extra_len; /* 0 for standard 3-matrix MoE */
} acrd_expert_load_item_t;

typedef struct acrd_expert_hello_t {
    uint32_t abi_version;                         /* MUST equal ACRD_CABI_VERSION */
    uint32_t struct_size;                         /* sizeof(acrd_expert_hello_t) */
    uint32_t server_version;                      /* 1 */
    uint32_t cpu_threads;
    uint64_t max_ram_bytes;
    uint64_t capabilities;                        /* Must include ACRD_CAP_EXPERT_FABRIC */
    uint32_t max_batch_tokens;                    /* 1..=1024 */
    uint16_t n_formats;                           /* <= ACRD_EXPERT_MAX_FORMATS (256) */
    uint16_t reserved0;                           /* MUST be 0 */
    uint32_t format_ids[ACRD_EXPERT_MAX_FORMATS]; /* First n_formats entries valid */
} acrd_expert_hello_t;

typedef int32_t (*acrd_expert_hello_fn)(
    void* ud,
    acrd_expert_hello_t* out_hello);

typedef int32_t (*acrd_expert_assign_fn)(
    void* ud,
    uint64_t plan_epoch,
    uint32_t n_layers,
    uint32_t n_experts,
    uint32_t n_embd,
    uint32_t ff_dim,
    uint32_t flags,
    const uint8_t* model_hash_32, /* NULL unless ACRD_ASSIGN_FLAG_HAS_MODEL_HASH */
    const acrd_expert_layer_spec_t* layer_specs,
    size_t n_layer_specs,
    const acrd_expert_id_pair_t* assignments,
    size_t n_assignments,
    uint32_t* out_total_assigned,
    uint64_t* out_allocated_bytes,
    uint32_t* out_reused_count,     /* already-loaded count when KEEP_EXISTING */
    uint8_t* out_missing_bitmap,    /* non-NULL iff KEEP_EXISTING set, pre-zeroed */
    size_t missing_bitmap_len);

typedef int32_t (*acrd_expert_load_fn)(
    void* ud,
    uint64_t plan_epoch,
    uint32_t flags,
    const acrd_expert_load_item_t* items,
    size_t n_items,
    uint32_t* out_total_loaded,
    uint64_t* out_loaded_bytes);

/*
 * Unified weighted-reduce ExpertEval callback:
 * - out_f32: [n_active_tokens * n_embd], pre-zeroed by accord-wire-c.
 * - out_compute_us: initialized to 0; if left 0, accord-wire-c fills wall callback duration.
 */
typedef int32_t (*acrd_expert_eval_fn)(
    void* ud,
    uint64_t plan_epoch,
    uint32_t layer_id,
    uint32_t n_embd,
    uint16_t n_active_tokens,
    uint16_t n_pairs,
    const acrd_expert_eval_pair_t* pairs,
    const float* weights_f32,
    const float* x_f32,
    float* out_f32,
    uint32_t* out_compute_us);

typedef struct acrd_expert_server_callbacks_t {
    uint32_t              abi_version; /* MUST equal ACRD_CABI_VERSION */
    uint32_t              struct_size; /* sizeof(acrd_expert_server_callbacks_t) */
    void*                 user_data;
    acrd_expert_hello_fn  on_hello;
    acrd_expert_assign_fn on_assign;
    acrd_expert_load_fn   on_load;
    acrd_expert_eval_fn   on_eval;
} acrd_expert_server_callbacks_t;

typedef struct acrd_expert_client_t acrd_expert_client_t;

typedef struct acrd_expert_client_config_t {
    uint32_t       abi_version;           /* MUST equal ACRD_CABI_VERSION */
    uint32_t       struct_size;           /* sizeof(acrd_expert_client_config_t) */
    const char*    addr;                  /* "host:port" */
    const char*    peer_id;               /* Optional initiator peer ID (NULL -> "accord-expert-client") */
    const char*    expected_responder_id; /* Optional responder peer ID (NULL -> "accord-expert-worker") */
    const uint8_t* secret;                /* Optional raw secret bytes (32..=128 B); if NULL, load 64-hex from file/env */
    size_t         secret_len;            /* 32..=128 when secret != NULL; 0 when secret == NULL */
    const char*    secret_file_path;      /* Optional 64-hex secret file (0600 on Unix); NULL -> ACCORD_EDGE_SECRET_FILE / ACCORD_CLUSTER_SECRET */
    uint8_t        wire_dtype;            /* ACRD_DTYPE_Q8_0 (4), BF16 (2), F16 (3), F32 (1) */
    uint8_t        initiator_role;        /* 0 -> ACRD_ROLE_HOST (default); or HEAD / STAGE / TAIL */
    uint16_t       reserved0;             /* MUST be 0 */
    uint32_t       io_timeout_secs;       /* 0 -> default 300s */
} acrd_expert_client_config_t;

typedef struct acrd_expert_assign_req_t {
    uint32_t                        abi_version;    /* MUST equal ACRD_CABI_VERSION */
    uint32_t                        struct_size;    /* sizeof(acrd_expert_assign_req_t) */
    uint64_t                        plan_epoch;
    uint32_t                        n_layers;
    uint32_t                        n_experts;
    uint32_t                        n_embd;
    uint32_t                        ff_dim;
    uint32_t                        flags;          /* ACRD_ASSIGN_FLAG_* */
    uint8_t                         has_model_hash; /* Non-zero -> attach model_hash[32] */
    uint8_t                         reserved0[3];   /* MUST be 0 */
    uint8_t                         model_hash[32];
    const acrd_expert_layer_spec_t* layer_specs;
    size_t                          n_layer_specs;
    const acrd_expert_id_pair_t*    assignments;
    size_t                          n_assignments;
} acrd_expert_assign_req_t;

typedef struct acrd_expert_assign_rsp_t {
    uint32_t abi_version;            /* MUST equal ACRD_CABI_VERSION */
    uint32_t struct_size;            /* sizeof(acrd_expert_assign_rsp_t) */
    uint64_t plan_epoch;             /* out */
    uint32_t accepted_count;         /* out */
    uint32_t total_assigned;         /* out */
    uint64_t allocated_bytes;        /* out */
    uint32_t reused_count;           /* out: already-loaded count (0 if !KEEP_EXISTING) */
    uint32_t reserved0;              /* MUST be 0 */
    uint8_t* out_missing_bitmap;     /* in/out: caller buffer, required when KEEP_EXISTING && n_assignments > 0 */
    size_t   missing_bitmap_cap;     /* in: capacity of out_missing_bitmap in bytes */
    size_t   out_missing_bitmap_len; /* out: actual bitmap bytes written */
} acrd_expert_assign_rsp_t;

typedef struct acrd_expert_load_req_t {
    uint32_t                       abi_version; /* MUST equal ACRD_CABI_VERSION */
    uint32_t                       struct_size; /* sizeof(acrd_expert_load_req_t) */
    uint64_t                       plan_epoch;
    const acrd_expert_load_item_t* items;
    size_t                         n_items;
    uint32_t                       flags;       /* ACRD_EXPERT_LOAD_FLAG_FINAL or 0 */
    uint32_t                       reserved0;   /* MUST be 0 */
} acrd_expert_load_req_t;

typedef struct acrd_expert_load_rsp_t {
    uint32_t abi_version;  /* MUST equal ACRD_CABI_VERSION */
    uint32_t struct_size;  /* sizeof(acrd_expert_load_rsp_t) */
    uint64_t plan_epoch;   /* out */
    uint32_t loaded_items; /* out */
    uint32_t total_loaded; /* out */
    uint64_t loaded_bytes; /* out */
} acrd_expert_load_rsp_t;

typedef struct acrd_expert_eval_req_t {
    uint32_t                       abi_version;     /* MUST equal ACRD_CABI_VERSION */
    uint32_t                       struct_size;     /* sizeof(acrd_expert_eval_req_t) */
    uint64_t                       plan_epoch;
    uint32_t                       layer_id;
    uint32_t                       n_embd;
    uint16_t                       n_active_tokens; /* 1..=1024 */
    uint16_t                       n_pairs;         /* 1..=8192 */
    uint8_t                        wire_dtype;      /* 0 -> client default; or F32/BF16/F16/Q8_0 */
    uint8_t                        eval_flags;      /* MUST be 0 */
    uint16_t                       reserved0;       /* MUST be 0 */
    const acrd_expert_eval_pair_t* pairs;           /* [n_pairs] */
    const float*                   weights_f32;     /* [n_pairs] finite f32 */
    const float*                   x_f32;           /* [n_active_tokens * n_embd] */
} acrd_expert_eval_req_t;

/* =========================================================================
 * Exact 9 Exported Symbols
 * ========================================================================= */

/* 1. Version query */
uint32_t acrd_cabi_version(void);

/* 2. Unified Stage Server (`stop_flag == NULL` = blocking) */
int32_t acrd_serve_stage_tcp(
    const acrd_server_config_t* srv_cfg,
    const acrd_stage_config_t* stage_cfg,
    const acrd_stage_callbacks_t* cbs,
    const volatile uint8_t* stop_flag);

/* 3. Unified Expert Server (`stop_flag == NULL` = blocking) */
int32_t acrd_serve_expert_tcp(
    const acrd_server_config_t* srv_cfg,
    const acrd_expert_server_callbacks_t* cbs,
    const volatile uint8_t* stop_flag);

/* 4-9. Unified Expert Client (int32_t functions return 0, -1, -2, or ACRD_ERR_TRANSPORT) */
acrd_expert_client_t* acrd_expert_client_connect(
    const acrd_expert_client_config_t* cfg,
    acrd_expert_hello_t* out_hello,
    char* err_buf,
    size_t err_cap);

void acrd_expert_client_destroy(acrd_expert_client_t* client);

int32_t acrd_expert_client_assign(
    acrd_expert_client_t* client,
    const acrd_expert_assign_req_t* req,
    acrd_expert_assign_rsp_t* out_rsp,
    char* err_buf,
    size_t err_cap);

int32_t acrd_expert_client_load(
    acrd_expert_client_t* client,
    const acrd_expert_load_req_t* req,
    acrd_expert_load_rsp_t* out_rsp,
    char* err_buf,
    size_t err_cap);

int32_t acrd_expert_client_eval_begin(
    acrd_expert_client_t* client,
    const acrd_expert_eval_req_t* req,
    char* err_buf,
    size_t err_cap);

int32_t acrd_expert_client_eval_finish(
    acrd_expert_client_t* client,
    float* out_f32,
    uint16_t expected_active_tokens,
    uint32_t* out_compute_us,
    uint32_t* out_wall_us,
    char* err_buf,
    size_t err_cap);

/* =========================================================================
 * Inline ABI Stamp Helpers
 * ========================================================================= */

static inline void acrd_server_config_stamp_abi(acrd_server_config_t* p) {
    if (!p) return;
    p->abi_version = ACRD_CABI_VERSION;
    p->struct_size = (uint32_t) sizeof(acrd_server_config_t);
}

static inline void acrd_stage_config_stamp_abi(acrd_stage_config_t* p) {
    if (!p) return;
    p->abi_version = ACRD_CABI_VERSION;
    p->struct_size = (uint32_t) sizeof(acrd_stage_config_t);
}

static inline void acrd_stage_callbacks_stamp_abi(acrd_stage_callbacks_t* p) {
    if (!p) return;
    p->abi_version = ACRD_CABI_VERSION;
    p->struct_size = (uint32_t) sizeof(acrd_stage_callbacks_t);
}

static inline void acrd_expert_server_callbacks_stamp_abi(acrd_expert_server_callbacks_t* p) {
    if (!p) return;
    p->abi_version = ACRD_CABI_VERSION;
    p->struct_size = (uint32_t) sizeof(acrd_expert_server_callbacks_t);
}

static inline void acrd_expert_client_config_stamp_abi(acrd_expert_client_config_t* p) {
    if (!p) return;
    p->abi_version = ACRD_CABI_VERSION;
    p->struct_size = (uint32_t) sizeof(acrd_expert_client_config_t);
}

static inline void acrd_expert_hello_stamp_abi(acrd_expert_hello_t* p) {
    if (!p) return;
    p->abi_version = ACRD_CABI_VERSION;
    p->struct_size = (uint32_t) sizeof(acrd_expert_hello_t);
}

static inline void acrd_expert_assign_req_stamp_abi(acrd_expert_assign_req_t* p) {
    if (!p) return;
    p->abi_version = ACRD_CABI_VERSION;
    p->struct_size = (uint32_t) sizeof(acrd_expert_assign_req_t);
}

static inline void acrd_expert_assign_rsp_stamp_abi(acrd_expert_assign_rsp_t* p) {
    if (!p) return;
    p->abi_version = ACRD_CABI_VERSION;
    p->struct_size = (uint32_t) sizeof(acrd_expert_assign_rsp_t);
}

static inline void acrd_expert_load_req_stamp_abi(acrd_expert_load_req_t* p) {
    if (!p) return;
    p->abi_version = ACRD_CABI_VERSION;
    p->struct_size = (uint32_t) sizeof(acrd_expert_load_req_t);
}

static inline void acrd_expert_load_rsp_stamp_abi(acrd_expert_load_rsp_t* p) {
    if (!p) return;
    p->abi_version = ACRD_CABI_VERSION;
    p->struct_size = (uint32_t) sizeof(acrd_expert_load_rsp_t);
}

static inline void acrd_expert_eval_req_stamp_abi(acrd_expert_eval_req_t* p) {
    if (!p) return;
    p->abi_version = ACRD_CABI_VERSION;
    p->struct_size = (uint32_t) sizeof(acrd_expert_eval_req_t);
}

#ifdef __cplusplus
}
#endif
