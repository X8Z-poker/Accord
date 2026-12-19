#!/usr/bin/env python3
"""Enforces Accord crate DAG, engine neutrality, 500-line shrink-only ratchet, and module docs.

Usage:
    python -B tools/check_boundaries.py                # Default mode (tolerates shrunk/split debt)
    python -B tools/check_boundaries.py --strict-stale # Ratchet mode (fails on stale debt entries)
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_style  # noqa: E402

ROOT = TOOLS_DIR.parent
SOFT_MAX_NON_TEST_RS_LINES = 500

APPROVED_EXTERNAL_DEPS: frozenset[str] = frozenset(
    {"anyhow", "clap", "half", "serde", "serde_json"}
)

ALLOWED_CRATE_DEPS: dict[str, frozenset[str]] = {
    "accord-wire": frozenset(),
    "accord-wire-c": frozenset({"accord-wire"}),
    "accord-engine": frozenset({"accord-wire"}),
    "accord-config": frozenset(),
    "accord-gguf": frozenset(),
    "accord-probe": frozenset(),
    "accord-planner": frozenset({"accord-config", "accord-gguf"}),
    "accord-cli": frozenset(
        {
            "accord-config",
            "accord-engine",
            "accord-gguf",
            "accord-planner",
            "accord-probe",
            "accord-wire",
        }
    ),
    "accord-ios-agent": frozenset(
        {
            "accord-cli",
            "accord-probe",
            "accord-wire",
            "accord-wire-c",
        }
    ),
    "accord-usb-bridge": frozenset(),
}

ALLOWED_CRATE_DEV_DEPS: dict[str, frozenset[str]] = {
    "accord-wire": frozenset(),
    "accord-wire-c": frozenset(),
    "accord-engine": frozenset({"accord-wire-c"}),
    "accord-config": frozenset(),
    "accord-gguf": frozenset(),
    "accord-probe": frozenset(),
    "accord-planner": frozenset(),
    "accord-cli": frozenset({"accord-wire-c"}),
    "accord-ios-agent": frozenset(),
    "accord-usb-bridge": frozenset(),
}

FORBIDDEN_SOURCE_CRATE_REFS: dict[str, frozenset[str]] = {
    "accord-wire": frozenset(
        {
            "accord_cli",
            "accord_config",
            "accord_engine",
            "accord_gguf",
            "accord_planner",
            "accord_probe",
        }
    ),
    "accord-wire-c": frozenset(
        {
            "accord_cli",
            "accord_config",
            "accord_engine",
            "accord_gguf",
            "accord_planner",
            "accord_probe",
        }
    ),
    "accord-engine": frozenset(
        {
            "accord_cli",
            "accord_config",
            "accord_gguf",
            "accord_planner",
            "accord_probe",
        }
    ),
}

# Engine-specific identifiers forbidden in core production code.
_ENGINE_NEUTRALITY_PARTS: tuple[str, ...] = (
    r"STRATA_",
    r"accord-engine-strata",
    r"accord-engine-llamacpp",
    r"llamacpp",
)
ENGINE_NEUTRALITY_RE = re.compile("|".join(_ENGINE_NEUTRALITY_PARTS), re.IGNORECASE)

# Module-prefix grandfathered engine-neutrality debt.
# Each key `<prefix>` matches `<prefix>.rs` and `<prefix>/**/*.rs`, allowing directory splits
# without updating this file until the debt is cleaned up under `--strict-stale`.
ENGINE_NEUTRALITY_DEBT: dict[str, int] = {}

# Shrink-only ratchet for production `.rs` files currently exceeding 500 non-test lines.
# Default mode allows shrinking or disappearing after module splits; `--strict-stale`
# requires tightening caps and removing resolved entries.
SHRINK_ONLY_OVER_500_DEBT: dict[str, int] = {}


def has_leading_module_doc(text: str) -> bool:
    """Return True if a leading `//!` or `/*!` inner doc comment appears before code items."""
    cleaned = text.lstrip("\ufeff")
    lines = cleaned.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        stripped = lines[i].strip()
        if not stripped:
            i += 1
            continue
        if stripped.startswith("//!") or stripped.startswith("/*!"):
            return True
        if stripped.startswith("#!["):
            depth = 0
            started = False
            while i < n:
                part = lines[i].split("//", 1)[0]
                for ch in part:
                    if ch == "[":
                        depth += 1
                        started = True
                    elif ch == "]":
                        depth -= 1
                i += 1
                if started and depth <= 0:
                    break
            continue
        return False
    return False


def _iter_manifest_dep_tables(
    data: dict[str, object],
) -> list[tuple[str, bool, dict[str, object]]]:
    tables: list[tuple[str, bool, dict[str, object]]] = []
    for section, is_dev in (
        ("dependencies", False),
        ("build-dependencies", False),
        ("dev-dependencies", True),
    ):
        tbl = data.get(section)
        if isinstance(tbl, dict):
            tables.append((section, is_dev, tbl))

    target_tbl = data.get("target")
    if isinstance(target_tbl, dict):
        for cfg_key, cfg_val in target_tbl.items():
            if not isinstance(cfg_val, dict):
                continue
            for section, is_dev in (
                ("dependencies", False),
                ("build-dependencies", False),
                ("dev-dependencies", True),
            ):
                tbl = cfg_val.get(section)
                if isinstance(tbl, dict):
                    tables.append((f"target.{cfg_key}.{section}", is_dev, tbl))
    return tables


def check_crate_dag_and_deps(root: Path) -> list[str]:
    """Validate workspace external deps and crate-to-crate dependency DAG."""
    errors: list[str] = []

    root_manifest = root / "Cargo.toml"
    if not root_manifest.is_file():
        return [f"Missing workspace Cargo.toml at {root_manifest}"]

    ws_data = tomllib.loads(root_manifest.read_text(encoding="utf-8"))
    ws_deps = ws_data.get("workspace", {}).get("dependencies", {})
    if isinstance(ws_deps, dict):
        for dep_key, spec in sorted(ws_deps.items()):
            pkg = (
                spec["package"]
                if isinstance(spec, dict) and isinstance(spec.get("package"), str)
                else dep_key
            )
            if pkg not in APPROVED_EXTERNAL_DEPS:
                errors.append(
                    f"Cargo.toml:[workspace.dependencies]: unapproved external crate {pkg!r} "
                    f"(approved: {sorted(APPROVED_EXTERNAL_DEPS)})"
                )

    crates_dir = root / "crates"
    if not crates_dir.is_dir():
        return errors + [f"Missing crates/ directory at {crates_dir}"]

    for manifest in sorted(crates_dir.glob("*/Cargo.toml")):
        rel = manifest.relative_to(root).as_posix()
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        pkg_tbl = data.get("package", {})
        crate_name = pkg_tbl.get("name") if isinstance(pkg_tbl, dict) else None
        if not isinstance(crate_name, str):
            errors.append(f"{rel}: missing [package].name")
            continue
        if crate_name not in ALLOWED_CRATE_DEPS:
            errors.append(
                f"{rel}: crate {crate_name!r} is not registered in ALLOWED_CRATE_DEPS"
            )
            continue

        allowed_deps = ALLOWED_CRATE_DEPS[crate_name]
        allowed_dev = allowed_deps | ALLOWED_CRATE_DEV_DEPS[crate_name]

        for section, is_dev, tbl in _iter_manifest_dep_tables(data):
            for dep_key, spec in sorted(tbl.items()):
                pkg = (
                    spec["package"]
                    if isinstance(spec, dict) and isinstance(spec.get("package"), str)
                    else dep_key
                )
                is_workspace_crate = pkg in ALLOWED_CRATE_DEPS or pkg.startswith("accord-")
                if is_workspace_crate:
                    allowed = allowed_dev if is_dev else allowed_deps
                    if pkg not in allowed:
                        errors.append(
                            f"{rel}:[{section}]: forbidden workspace dependency {pkg!r} "
                            f"for {crate_name!r} (allowed: {sorted(allowed)})"
                        )
                elif pkg not in APPROVED_EXTERNAL_DEPS:
                    errors.append(
                        f"{rel}:[{section}]: unapproved external dependency {pkg!r} "
                        f"(approved: {sorted(APPROVED_EXTERNAL_DEPS)})"
                    )

    return errors


def _match_neutrality_prefix(rel_posix: str) -> str | None:
    best: str | None = None
    for prefix in ENGINE_NEUTRALITY_DEBT:
        if rel_posix == f"{prefix}.rs" or rel_posix.startswith(f"{prefix}/"):
            if best is None or len(prefix) > len(best):
                best = prefix
    return best


def check_source_contracts(
    root: Path, strict_stale: bool = False
) -> tuple[list[str], int, int]:
    """Check source-level imports, engine neutrality, 500-line ratchet, and `//!` docs."""
    errors: list[str] = []
    prod_rs_counts: dict[str, int] = {}
    neutrality_counts: dict[str, int] = {prefix: 0 for prefix in ENGINE_NEUTRALITY_DEBT}
    crates_dir = root / "crates"

    for crate_dir in sorted(p for p in crates_dir.iterdir() if p.is_dir()):
        manifest = crate_dir / "Cargo.toml"
        src_dir = crate_dir / "src"
        if not manifest.is_file() or not src_dir.is_dir():
            continue

        crate_name = crate_dir.name
        test_only_rs = check_style.build_test_only_rs_set(crate_dir)
        forbidden_refs = FORBIDDEN_SOURCE_CRATE_REFS.get(crate_name, frozenset())

        for rs_file in sorted(src_dir.rglob("*.rs")):
            if not rs_file.is_file():
                continue
            resolved = rs_file.resolve()
            if resolved in test_only_rs:
                continue

            rel = resolved.relative_to(root.resolve()).as_posix()
            text = resolved.read_text(encoding="utf-8", errors="replace")
            non_test_lines = check_style.iter_non_test_rs_lines(text)
            line_count = len(non_test_lines)
            prod_rs_counts[rel] = line_count

            # 1. Leading module docstring guard.
            if not has_leading_module_doc(text):
                errors.append(
                    f"{rel}: missing leading `//!` module docstring before first code item"
                )

            # 2. Lower-layer source import boundary guard.
            if forbidden_refs:
                non_test_code = "\n".join(line for _, line in non_test_lines)
                seen_bad: set[str] = set()
                for kind, val in check_style.tokenize_rust(non_test_code):
                    if kind == "IDENT" and val in forbidden_refs and val not in seen_bad:
                        seen_bad.add(val)
                        errors.append(
                            f"{rel}: forbidden reference to upper-layer crate {val!r} "
                            f"inside {crate_name!r}"
                        )

            # 3. Engine-neutrality lint (module-prefix shrink-only debt).
            file_matches: list[tuple[int, str]] = []
            for lineno, line in non_test_lines:
                for m in ENGINE_NEUTRALITY_RE.finditer(line):
                    file_matches.append((lineno, m.group(0)))

            if file_matches:
                prefix = _match_neutrality_prefix(rel)
                if prefix is None:
                    for lineno, matched in file_matches:
                        errors.append(
                            f"{rel}:{lineno}: engine-specific term {matched!r} in core code "
                            "(not in ENGINE_NEUTRALITY_DEBT)"
                        )
                else:
                    neutrality_counts[prefix] += len(file_matches)

            # 4. 500-line soft target shrink-only ratchet.
            if line_count > SOFT_MAX_NON_TEST_RS_LINES:
                cap = SHRINK_ONLY_OVER_500_DEBT.get(rel)
                if cap is None:
                    errors.append(
                        f"{rel}: {line_count} non-test lines exceeds soft limit "
                        f"({SOFT_MAX_NON_TEST_RS_LINES}) and is not in SHRINK_ONLY_OVER_500_DEBT"
                    )
                elif line_count > cap:
                    errors.append(
                        f"{rel}: {line_count} non-test lines grew above shrink-only cap ({cap})"
                    )

    # Validate module-prefix engine-neutrality caps and stale entries.
    for prefix, cap in sorted(ENGINE_NEUTRALITY_DEBT.items()):
        actual = neutrality_counts[prefix]
        if actual > cap:
            errors.append(
                f"ENGINE_NEUTRALITY_DEBT[{prefix!r}]: {actual} matches exceeds cap ({cap})"
            )
        elif strict_stale and actual < cap:
            action = "remove entry" if actual == 0 else f"lower cap to {actual}"
            errors.append(
                f"ENGINE_NEUTRALITY_DEBT[{prefix!r}]: stale cap {cap} (actual {actual}; {action})"
            )

    # Validate stale entries in SHRINK_ONLY_OVER_500_DEBT under `--strict-stale`.
    if strict_stale:
        for rel, cap in sorted(SHRINK_ONLY_OVER_500_DEBT.items()):
            actual = prod_rs_counts.get(rel)
            if actual is None:
                errors.append(
                    f"SHRINK_ONLY_OVER_500_DEBT[{rel!r}]: stale entry (file removed/split or test-only)"
                )
            elif actual <= SOFT_MAX_NON_TEST_RS_LINES:
                errors.append(
                    f"SHRINK_ONLY_OVER_500_DEBT[{rel!r}]: stale entry "
                    f"(actual {actual} <= {SOFT_MAX_NON_TEST_RS_LINES}; remove entry)"
                )
            elif actual < cap:
                errors.append(
                    f"SHRINK_ONLY_OVER_500_DEBT[{rel!r}]: stale cap {cap} "
                    f"(actual {actual}; lower cap to {actual})"
                )

    over_500_count = sum(1 for n in prod_rs_counts.values() if n > SOFT_MAX_NON_TEST_RS_LINES)
    return errors, len(prod_rs_counts), over_500_count


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(
        description="Enforce Accord crate boundaries, engine neutrality, 500-line ratchet, and //! docs."
    )
    parser.add_argument(
        "--strict-stale",
        action="store_true",
        help="Fail when grandfathered debt entries are resolved, missing, or over-provisioned.",
    )
    args = parser.parse_args(argv)

    errors = check_crate_dag_and_deps(root)
    src_errors, prod_count, over_500_count = check_source_contracts(
        root, strict_stale=args.strict_stale
    )
    errors.extend(src_errors)

    if errors:
        for err in errors:
            print(f"[FAIL] {err}", file=sys.stderr)
        return 1

    mode = "strict-stale" if args.strict_stale else "default"
    print(
        f"[OK] Accord boundary check passed (mode={mode}, {prod_count} prod .rs files, "
        f"{over_500_count} grandfathered >{SOFT_MAX_NON_TEST_RS_LINES}L, "
        f"0 DAG/neutrality/docstring violations)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
