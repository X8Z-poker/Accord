## Summary

- Linked Issue: `#<issue-number>`
- What changed and why:

## Boundary & Policy Checklist

- [ ] **MIT license boundary**: No non-MIT upstream engine code or third-party engine test assets added to `Accord` core.
- [ ] **No new external crates**: `Cargo.lock` remains offline-buildable with existing workspace dependencies (or new dependency was explicitly pre-approved in the linked Issue).
- [ ] **Style & hygiene**: All `.rs` files satisfy the `<= 500` non-test line soft cap (`<= 800` hard cap), `python tools/check_style.py` and `python -B tools/check_boundaries.py --strict-stale` pass, and no RFC 1918 private IPs, personal home paths, or secrets were introduced.
- [ ] **No OS mutation**: No code modifies host OS settings (firewall, power plan, QuickEdit, VPN).
- [ ] **Sensitive boundary notice**: Does this PR touch authentication/crypto, distribution/release pipelines, or license boundaries? (`Yes` / `No` — if `Yes`, explain below; these PRs require explicit hold & review.)

## Verification Matrix (`Passed` / `Failed` / `Not run`)

| Check | Status (`Passed` / `Failed` / `Not run`) | Environment / Command / Notes |
| --- | --- | --- |
| `python tools/check_style.py` | `Not run` | |
| `python -B tools/check_boundaries.py --strict-stale` | `Not run` | |
| `cargo test --offline --workspace` | `Not run` | |
| `cargo test --offline -p accord-wire --no-default-features` | `Not run` | |
| Gateway HTTP/SSE & auth tests | `Not run` | |
| `TailOutput` / `accord-wire-c` C-ABI v4 loopback (and EP if applicable) | `Not run` | |
| Multi-PC heterogeneous hardware run | `Not run` | Separate TTFT (Prefill) / Decode step interval / accepted tokens/window (when applicable) / actual wire bytes (including taps, when applicable) / peak RAM-VRAM if run |
| `shm://` loopback (**Experimental**) | `Not run` | |
