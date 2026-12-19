// AccordBridge.h
//
// MIT License. Objective-C/C bridging header for the Accord iOS / iPadOS app.
// Exposes the single-staticlib Rust agent C-ABI (`accord_ios_agent.h`) and the
// engine-neutral link-time C-ABI symbols implemented by the statically linked
// Accord engine worker library, along with compile-time type-checked helpers.

#ifndef ACCORD_IOS_BRIDGE_H
#define ACCORD_IOS_BRIDGE_H

#include <fcntl.h>
#include <stdio.h>

#include "accord_ios_agent.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Engine-neutral link-time C-ABI symbols provided by the statically linked
/// Accord-compatible iOS worker library (`libaccord_ios_engine.a`).
extern const char* accord_ios_engine_plugin_name(void);

extern int accord_ios_engine_capabilities_json(
    void* ctx,
    char* out_buf,
    size_t out_cap,
    size_t* out_len
);

extern int accord_ios_engine_probe_json(
    void* ctx,
    char* out_buf,
    size_t out_cap,
    size_t* out_len
);

extern int accord_ios_engine_run_worker(
    void* ctx,
    int argc,
    const char* const* argv,
    const char* edge_secret_hex,
    const volatile uint8_t* stop_flag,
    char* err_buf,
    size_t err_cap
);

/// Build a fully populated `accord_ios_engine_vtable_t` bound to the statically
/// linked engine C-ABI entrypoints. Keeping vtable construction in C guarantees
/// exact function-pointer compatibility (including `const volatile uint8_t*`
/// and `const char* const*`), a static-lifetime `plugin_name`, and exact `struct_size`.
static inline accord_ios_engine_vtable_t accord_ios_make_engine_vtable(void) {
    accord_ios_engine_vtable_t vtable = {0};
    vtable.abi_version = ACCORD_IOS_AGENT_ABI_VERSION;
    vtable.struct_size = (uint32_t)sizeof(accord_ios_engine_vtable_t);
    vtable.plugin_name = accord_ios_engine_plugin_name();
    vtable.get_capabilities_json = accord_ios_engine_capabilities_json;
    vtable.get_probe_json = accord_ios_engine_probe_json;
    vtable.run_worker = accord_ios_engine_run_worker;
    vtable.user_ctx = NULL;
    return vtable;
}

/// Run the statically linked engine worker in-process from Swift.
/// Wrapping `accord_ios_engine_run_worker` in C guarantees exact compatibility for
/// `const volatile uint8_t*` stop flags and `const char* const*` argv pointers.
static inline int accord_ios_run_engine_worker(
    int argc,
    const char* const* argv,
    const char* edge_secret_hex,
    const uint8_t* stop_flag,
    char* err_buf,
    size_t err_cap
) {
    return accord_ios_engine_run_worker(
        NULL,
        argc,
        argv,
        edge_secret_hex,
        (const volatile uint8_t*)stop_flag,
        err_buf,
        err_cap
    );
}

/// Atomically publish a cooperative stop flag value to a running worker thread.
static inline void accord_ios_set_stop_flag(uint8_t* stop_flag, uint8_t value) {
    if (stop_flag != NULL) {
        __atomic_store_n((volatile uint8_t*)stop_flag, value, __ATOMIC_RELEASE);
    }
}

/// Mark a POSIX file descriptor non-blocking (wraps variadic `fcntl` for Swift).
/// Returns 0 on success, -1 on failure.
static inline int accord_ios_set_fd_nonblock(int fd) {
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0) {
        return -1;
    }
    return fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

#ifdef __cplusplus
}
#endif

#endif // ACCORD_IOS_BRIDGE_H
