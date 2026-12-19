#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ACCORD_IOS_AGENT_ABI_VERSION 1u
#define ACCORD_IOS_LOG_ROLE_ALL 0u
#define ACCORD_IOS_LOG_ROLE_AGENT 1u
#define ACCORD_IOS_LOG_ROLE_STAGE 2u
#define ACCORD_IOS_LOG_ROLE_EXPERT 3u

typedef struct accord_ios_engine_vtable_t {
    uint32_t abi_version;
    uint32_t struct_size;
    const char* plugin_name;
    int (*get_capabilities_json)(void* ctx, char* out_buf, size_t out_cap, size_t* out_len);
    int (*get_probe_json)(void* ctx, char* out_buf, size_t out_cap, size_t* out_len);
    int (*run_worker)(
        void* ctx,
        int argc,
        const char* const* argv,
        const char* edge_secret_hex,
        const volatile uint8_t* stop_flag,
        char* err_buf,
        size_t err_cap
    );
    void* user_ctx;
} accord_ios_engine_vtable_t;

typedef void (*accord_ios_log_cb_t)(void* ctx, int level, const char* msg_utf8);
typedef void (*accord_ios_status_cb_t)(void* ctx, const char* status_json_utf8);
typedef struct accord_ios_agent_handle accord_ios_agent_handle_t;

int accord_ios_set_home_dir(const char* home_dir_utf8, char* err_buf, size_t err_cap);
int accord_ios_memory_diag_json(char* out_buf, size_t out_cap, size_t* out_len);
int accord_ios_join_host(
    const char* host_addr_utf8,
    const char* join_code_utf8,
    const char* island_name_utf8,
    uint16_t agent_listen_port,
    char* out_result_json,
    size_t out_cap,
    char* err_buf,
    size_t err_cap
);
accord_ios_agent_handle_t* accord_ios_agent_start(
    const char* bind_addr_utf8,
    const char* island_name_utf8,
    uint16_t stage_port_override,
    uint16_t expert_port_override,
    const accord_ios_engine_vtable_t* engine,
    accord_ios_log_cb_t log_cb,
    accord_ios_status_cb_t status_cb,
    void* cb_ctx,
    char* err_buf,
    size_t err_cap
);
int accord_ios_agent_status_json(
    const accord_ios_agent_handle_t* handle,
    char* out_buf,
    size_t out_cap,
    size_t* out_len
);
void accord_ios_agent_stop(accord_ios_agent_handle_t* handle);
int accord_ios_clear_cache(uint64_t* out_freed_bytes, char* err_buf, size_t err_cap);
int accord_ios_unlink_all(char* err_buf, size_t err_cap);
void accord_ios_agent_push_log(
    uint8_t role,
    const char* source_utf8,
    const char* line_utf8
);
void accord_ios_agent_set_device_telemetry(
    const char* thermal_state_utf8,
    int32_t battery_pct,
    int32_t charging,
    uint64_t metal_working_set_bytes
);

#ifdef __cplusplus
}
#endif
