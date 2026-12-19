//! `cargo-fuzz` target for `accord-config` TOML, JSON, and budget parsers.
//!
//! - **Inputs**: Arbitrary byte slices from libFuzzer; valid UTF-8 slices are forwarded to
//!   the TOML, JSON, validation, and byte-budget/layer-range parsers.
//! - **Outputs**: Exercises `ClusterConfig::parse_accord_toml`, `LocalConfig::parse_toml`,
//!   `ClusterConfig::from_json_str`, semantic validation, and scalar helpers with zero panics.
//! - **Invariants**: Deep nesting, duplicate keys, invalid escapes, and multi-byte UTF-8
//!   inputs must always return `Ok` or `Err` without stack overflow or panics.

#![no_main]

use accord_config::{
    BudgetSpec, ClusterConfig, LocalConfig, parse_byte_quantity, parse_layer_range,
};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };

    if let Ok(cfg) = ClusterConfig::parse_accord_toml(text) {
        let _ = cfg.validate();
    }
    if let Ok(local) = LocalConfig::parse_toml(text) {
        let _ = local.validate();
    }
    if let Ok(cfg) = ClusterConfig::from_json_str(text) {
        let _ = cfg.validate();
    }

    let _ = text.parse::<BudgetSpec>();
    let _ = parse_byte_quantity(text);
    let _ = parse_layer_range(text);
});
