#!/usr/bin/env python3
"""Enforces Accord readability (<= 800 non-test lines/file) and repo hygiene.

Usage:
    python tools/check_style.py                    # Check entire repository
    python tools/check_style.py crates/accord-gguf # Check specific paths only
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_NON_TEST_RS_LINES = 800

SKIP_DIRS = {".git", "target", "__pycache__", ".venv", "node_modules"}
BINARY_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".ico",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".exe",
    ".dll",
    ".so",
    ".dylib",
    ".gguf",
    ".bin",
}

OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
DOT = r"\."

FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "RFC 1918 private IP (10/8)",
        re.compile(rf"(?<![\d.])10{DOT}{OCTET}{DOT}{OCTET}{DOT}{OCTET}(?![\d.])"),
    ),
    (
        "RFC 1918 private IP (172.16/12)",
        re.compile(
            rf"(?<![\d.])172{DOT}(?:1[6-9]|2\d|3[01]){DOT}{OCTET}{DOT}{OCTET}(?![\d.])"
        ),
    ),
    (
        "RFC 1918 private IP (192.168/16)",
        re.compile(rf"(?<![\d.])192{DOT}168{DOT}{OCTET}{DOT}{OCTET}(?![\d.])"),
    ),
    (
        "Windows user home path",
        re.compile(r"(?:[A-Za-z]:[/\\]|\\\\)users[/\\]", re.IGNORECASE),
    ),
    (
        "Unix/macOS personal home path",
        re.compile(
            r"(?<![A-Za-z0-9_])/(?:home|Users)/(?!<user>|user\b|your[_-]?user\b|accord\b)[A-Za-z0-9._-]+"
        ),
    ),
]

CFG_TEST_RE = re.compile(r"^\s*#\[cfg\(test\)\]")
MOD_DECL_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+[A-Za-z_][A-Za-z0-9_]*\b")
ATTR_OR_COMMENT_RE = re.compile(r"^\s*(?:#\[.*\]|//.*|/\*.*\*/)?\s*$")

Token = tuple[str, str]
MATCHING_DELIMS = {"(": ")", "[": "]", "{": "}"}


def iter_non_test_rs_lines(text: str) -> list[tuple[int, str]]:
    """Return `(lineno, line)` pairs for non-test lines in a Rust source file.

    If `#[cfg(test)]` guards a `mod ...` test block at the tail of the file, all
    lines strictly before `#[cfg(test)]` are included. If a file places a small
    `#[cfg(test)]` helper item before further production code, only that item is
    excluded so production code below it is still included accurately.
    """
    lines = text.splitlines()
    n = len(lines)
    out: list[tuple[int, str]] = []
    i = 0
    while i < n:
        if CFG_TEST_RE.match(lines[i]):
            j = i + 1
            same_line_rest = CFG_TEST_RE.sub("", lines[i]).strip()
            is_mod = bool(MOD_DECL_RE.match(same_line_rest))
            while not is_mod and j < n and ATTR_OR_COMMENT_RE.match(lines[j]):
                j += 1
            if not is_mod and j < n and MOD_DECL_RE.match(lines[j]):
                is_mod = True

            k = i
            depth = 0
            saw_brace = False
            while k < n:
                code_part = lines[k].split("//", 1)[0]
                opens = code_part.count("{")
                closes = code_part.count("}")
                if opens > 0:
                    saw_brace = True
                depth += opens - closes
                if saw_brace and depth <= 0:
                    k += 1
                    break
                if not saw_brace and ";" in code_part:
                    k += 1
                    break
                k += 1

            if is_mod and k >= n:
                break
            i = k
            continue

        out.append((i + 1, lines[i]))
        i += 1
    return out


def count_non_test_rs_lines(text: str) -> int:
    """Count non-test lines in a Rust source file (lines before `#[cfg(test)]`)."""
    return len(iter_non_test_rs_lines(text))


def _unescape_rust_string(raw: str) -> str:
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n:
            nxt = raw[i + 1]
            if nxt in ('"', "'", "\\"):
                out.append(nxt)
                i += 2
                continue
            if nxt == "n":
                out.append("\n")
                i += 2
                continue
            if nxt == "r":
                out.append("\r")
                i += 2
                continue
            if nxt == "t":
                out.append("\t")
                i += 2
                continue
            out.append(nxt)
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def tokenize_rust(text: str) -> list[Token]:
    """Tokenize Rust source while stripping line/nested-block comments and strings."""
    tokens: list[Token] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue

        # Line comment.
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            nl = text.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue

        # Nested block comment.
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if text[i : i + 2] == "/*":
                    depth += 1
                    i += 2
                elif text[i : i + 2] == "*/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            continue

        # Raw strings: r"...", r#"..."#, br#"..."#, cr#"..."#.
        if ch in ("r", "b", "c"):
            j = i
            if ch in ("b", "c") and j + 1 < n and text[j + 1] == "r":
                j += 1
            if text[j] == "r":
                k = j + 1
                while k < n and text[k] == "#":
                    k += 1
                if k < n and text[k] == '"':
                    hashes = k - (j + 1)
                    close_seq = '"' + ("#" * hashes)
                    start = k + 1
                    end = text.find(close_seq, start)
                    if end == -1:
                        tokens.append(("STRING", text[start:]))
                        i = n
                    else:
                        tokens.append(("STRING", text[start:end]))
                        i = end + len(close_seq)
                    continue

        # Normal, byte, or C string literal.
        if ch == '"' or (ch in ("b", "c") and i + 1 < n and text[i + 1] == '"'):
            q = i if ch == '"' else i + 1
            j = q + 1
            while j < n:
                c = text[j]
                if c == "\\":
                    j += 2
                    continue
                if c == '"':
                    break
                j += 1
            tokens.append(("STRING", _unescape_rust_string(text[q + 1 : j])))
            i = min(j + 1, n)
            continue

        # Byte char literal: b'...'.
        if ch == "b" and i + 1 < n and text[i + 1] == "'":
            j = i + 2
            if j < n and text[j] == "\\":
                j += 2
            while j < n and text[j] != "'" and text[j] != "\n":
                j += 1
            tokens.append(("CHAR", text[i : min(j + 1, n)]))
            i = min(j + 1, n)
            continue

        # Char literal vs lifetime.
        if ch == "'":
            if i + 1 < n and text[i + 1] == "\\":
                j = i + 2
                if j < n:
                    j += 1
                while j < n and text[j] != "'" and text[j] != "\n":
                    j += 1
                tokens.append(("CHAR", text[i : min(j + 1, n)]))
                i = min(j + 1, n)
                continue
            if i + 2 < n and text[i + 1] != "\n" and text[i + 2] == "'":
                tokens.append(("CHAR", text[i : i + 3]))
                i += 3
                continue
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            tokens.append(("LIFETIME", text[i:j]))
            i = j
            continue

        # Raw identifier: r#ident.
        if (
            ch == "r"
            and i + 2 < n
            and text[i + 1] == "#"
            and (text[i + 2].isalpha() or text[i + 2] == "_")
        ):
            j = i + 3
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            tokens.append(("RAW_IDENT", text[i + 2 : j]))
            i = j
            continue

        # Identifier.
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            tokens.append(("IDENT", text[i:j]))
            i = j
            continue

        # Numbers (consume whole token so suffixes never look like identifiers).
        if ch.isdigit():
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            tokens.append(("NUM", text[i:j]))
            i = j
            continue

        tokens.append(("PUNCT", ch))
        i += 1

    return tokens


def _find_matching_delim(tokens: list[Token], open_idx: int) -> int:
    opener = tokens[open_idx][1]
    closer = MATCHING_DELIMS[opener]
    depth = 0
    for idx in range(open_idx, len(tokens)):
        tok = tokens[idx]
        if tok == ("PUNCT", opener):
            depth += 1
        elif tok == ("PUNCT", closer):
            depth -= 1
            if depth == 0:
                return idx
    return len(tokens) - 1


def _split_top_level_commas(tokens: list[Token]) -> list[list[Token]]:
    parts: list[list[Token]] = []
    cur: list[Token] = []
    depth = 0
    for tok in tokens:
        if tok[0] == "PUNCT" and tok[1] in ("(", "[", "{"):
            depth += 1
        elif tok[0] == "PUNCT" and tok[1] in (")", "]", "}"):
            depth = max(0, depth - 1)
        if depth == 0 and tok == ("PUNCT", ","):
            if cur:
                parts.append(cur)
                cur = []
            continue
        cur.append(tok)
    if cur:
        parts.append(cur)
    return parts


def _eval_cfg_pred(tokens: list[Token]) -> bool:
    if not tokens:
        return False
    if len(tokens) == 1 and tokens[0] == ("IDENT", "test"):
        return True
    if (
        len(tokens) >= 3
        and tokens[0][0] == "IDENT"
        and tokens[1] == ("PUNCT", "(")
        and tokens[-1] == ("PUNCT", ")")
    ):
        op = tokens[0][1]
        inner = tokens[2:-1]
        if op == "all":
            subs = _split_top_level_commas(inner)
            return any(_eval_cfg_pred(sub) for sub in subs)
        if op == "any":
            subs = _split_top_level_commas(inner)
            return bool(subs) and all(_eval_cfg_pred(sub) for sub in subs)
        if op == "not":
            return False
    return False


def _attrs_info(attrs: list[list[Token]]) -> tuple[bool, str | None]:
    is_cfg_test = False
    path_attr: str | None = None
    for attr in attrs:
        if (
            len(attr) >= 3
            and attr[0] == ("IDENT", "cfg")
            and attr[1] == ("PUNCT", "(")
            and attr[-1] == ("PUNCT", ")")
        ):
            if _eval_cfg_pred(attr[2:-1]):
                is_cfg_test = True
        elif (
            len(attr) == 3
            and attr[0] == ("IDENT", "path")
            and attr[1] == ("PUNCT", "=")
            and attr[2][0] == "STRING"
        ):
            path_attr = attr[2][1]
    return is_cfg_test, path_attr


def _parse_rs_module_refs(
    text: str,
) -> tuple[
    list[tuple[str, bool, str | None, list[tuple[str, str | None]]]],
    list[str],
]:
    """Parse external `mod` declarations and non-test `include!()` paths."""
    tokens = tokenize_rust(text)
    n = len(tokens)

    ext_mods: list[tuple[str, bool, str | None, list[tuple[str, str | None]]]] = []
    non_test_includes: list[str] = []

    # Each scope entry: (is_mod, mod_name, path_attr, is_cfg_test)
    scope_stack: list[tuple[bool, str | None, str | None, bool]] = []
    pending_attrs: list[list[Token]] = []
    item_cfg_test = False

    def cur_scope_cfg_test() -> bool:
        return bool(scope_stack) and scope_stack[-1][3]

    def cur_inline_chain() -> list[tuple[str, str | None]]:
        return [
            (mod_name, path_attr)
            for is_mod, mod_name, path_attr, _ in scope_stack
            if is_mod and mod_name is not None
        ]

    i = 0
    while i < n:
        tok = tokens[i]

        # Inner attribute `#![...]` or outer attribute `#[...]`.
        if tok == ("PUNCT", "#"):
            if i + 2 < n and tokens[i + 1] == ("PUNCT", "!") and tokens[i + 2] == ("PUNCT", "["):
                end = _find_matching_delim(tokens, i + 2)
                i = end + 1
                continue
            if i + 1 < n and tokens[i + 1] == ("PUNCT", "["):
                end = _find_matching_delim(tokens, i + 1)
                pending_attrs.append(tokens[i + 2 : end])
                i = end + 1
                continue

        # Check for `[pub[(...)]] mod <ident> (; | {)`.
        mod_kw_idx: int | None = None
        if tok == ("IDENT", "mod"):
            mod_kw_idx = i
        elif tok == ("IDENT", "pub"):
            j = i + 1
            if j < n and tokens[j] == ("PUNCT", "("):
                j = _find_matching_delim(tokens, j) + 1
            if j < n and tokens[j] == ("IDENT", "mod"):
                mod_kw_idx = j

        if (
            mod_kw_idx is not None
            and mod_kw_idx + 2 < n
            and tokens[mod_kw_idx + 1][0] in ("IDENT", "RAW_IDENT")
            and tokens[mod_kw_idx + 2] in (("PUNCT", ";"), ("PUNCT", "{"))
        ):
            mod_ident = tokens[mod_kw_idx + 1][1]
            attr_cfg_test, path_attr = _attrs_info(pending_attrs)
            eff_cfg_test = cur_scope_cfg_test() or item_cfg_test or attr_cfg_test
            pending_attrs.clear()
            item_cfg_test = False

            if tokens[mod_kw_idx + 2] == ("PUNCT", ";"):
                ext_mods.append((mod_ident, eff_cfg_test, path_attr, cur_inline_chain()))
                i = mod_kw_idx + 3
                continue
            scope_stack.append((True, mod_ident, path_attr, eff_cfg_test))
            i = mod_kw_idx + 3
            continue

        # Check for `include!(...)` macro invocation.
        if (
            tok == ("IDENT", "include")
            and i + 2 < n
            and tokens[i + 1] == ("PUNCT", "!")
            and tokens[i + 2][0] == "PUNCT"
            and tokens[i + 2][1] in MATCHING_DELIMS
        ):
            attr_cfg_test, _ = _attrs_info(pending_attrs)
            eff_cfg_test = cur_scope_cfg_test() or item_cfg_test or attr_cfg_test
            pending_attrs.clear()
            end = _find_matching_delim(tokens, i + 2)
            inner = tokens[i + 3 : end]
            if inner and inner[-1] == ("PUNCT", ","):
                inner = inner[:-1]
            if not eff_cfg_test and len(inner) == 1 and inner[0][0] == "STRING":
                non_test_includes.append(inner[0][1])
            i = end + 1
            continue

        # Any other token consumes pending outer attributes onto the current item.
        if pending_attrs:
            attr_cfg_test, _ = _attrs_info(pending_attrs)
            if attr_cfg_test:
                item_cfg_test = True
            pending_attrs.clear()

        if tok == ("PUNCT", "{"):
            scope_stack.append((False, None, None, cur_scope_cfg_test() or item_cfg_test))
            item_cfg_test = False
        elif tok == ("PUNCT", "}"):
            if scope_stack:
                scope_stack.pop()
            item_cfg_test = False
        elif tok == ("PUNCT", ";"):
            item_cfg_test = False

        i += 1

    return ext_mods, non_test_includes


def find_crate_dir(path: Path, root: Path = ROOT) -> Path | None:
    """Return the nearest enclosing crate directory containing `Cargo.toml`."""
    resolved_root = root.resolve()
    cur = path.resolve().parent
    while True:
        manifest = cur / "Cargo.toml"
        if manifest.is_file():
            return cur
        if cur == resolved_root or cur.parent == cur:
            break
        cur = cur.parent
    return None


def _crate_root_files(crate_dir: Path) -> set[Path]:
    roots: set[Path] = set()
    src_dir = crate_dir / "src"
    for name in ("lib.rs", "main.rs"):
        cand = src_dir / name
        if cand.is_file():
            roots.add(cand.resolve())
    bin_dir = src_dir / "bin"
    if bin_dir.is_dir():
        for cand in bin_dir.glob("*.rs"):
            if cand.is_file():
                roots.add(cand.resolve())
        for cand in bin_dir.glob("*/main.rs"):
            if cand.is_file():
                roots.add(cand.resolve())

    manifest = crate_dir / "Cargo.toml"
    if manifest.is_file():
        try:
            data = tomllib.loads(manifest.read_text(encoding="utf-8", errors="replace"))
        except tomllib.TOMLDecodeError:
            data = {}
        lib_tbl = data.get("lib")
        if isinstance(lib_tbl, dict) and isinstance(lib_tbl.get("path"), str):
            cand = (crate_dir / lib_tbl["path"]).resolve()
            if cand.is_file():
                roots.add(cand)
        bins = data.get("bin")
        if isinstance(bins, list):
            for entry in bins:
                if isinstance(entry, dict) and isinstance(entry.get("path"), str):
                    cand = (crate_dir / entry["path"]).resolve()
                    if cand.is_file():
                        roots.add(cand)
    return roots


def _resolve_mod_targets(
    parent_file: Path,
    crate_roots: set[Path],
    mod_ident: str,
    path_attr: str | None,
    inline_chain: list[tuple[str, str | None]],
) -> list[Path]:
    parent_is_dir_owner = (
        parent_file.name in {"lib.rs", "main.rs", "mod.rs"} or parent_file in crate_roots
    )
    dir_path = parent_file.parent if parent_is_dir_owner else parent_file.parent / parent_file.stem

    for idx, (inl_name, inl_path) in enumerate(inline_chain):
        if inl_path is not None:
            base = parent_file.parent if idx == 0 else dir_path
            dir_path = base / inl_path
        else:
            dir_path = dir_path / inl_name

    if path_attr is not None:
        if not inline_chain:
            cands = [(parent_file.parent / path_attr).resolve()]
            if not parent_is_dir_owner:
                cands.append((dir_path / path_attr).resolve())
        else:
            cands = [
                (dir_path / path_attr).resolve(),
                (parent_file.parent / path_attr).resolve(),
            ]
        for cand in cands:
            if cand.is_file():
                return [cand]
        return [cands[0]]

    targets: list[Path] = []
    for cand in (
        (dir_path / f"{mod_ident}.rs").resolve(),
        (dir_path / mod_ident / "mod.rs").resolve(),
    ):
        if cand.is_file():
            targets.append(cand)
    return targets


def build_test_only_rs_set(crate_dir: Path) -> set[Path]:
    """Resolve all test-only `.rs` files in `crate_dir` via Cargo layout and `#[cfg(test)] mod` graph.

    Rules:
    1. Cargo integration tests (`<crate_dir>/tests/**/*.rs`) are test-only.
    2. Crate roots (`src/lib.rs`, `src/main.rs`, `src/bin/*.rs`, explicit manifest targets)
       are NEVER test-only.
    3. A file `F` under `src/` is test-only iff it has at least one incoming `mod`
       declaration, zero non-test `include!()` references, and every incoming
       `(parent, is_cfg_test)` declaration either has `is_cfg_test == True` or comes
       from a `parent` already proven test-only (least fixed point).
    """
    crate_dir = crate_dir.resolve()
    test_only: set[Path] = set()

    tests_dir = crate_dir / "tests"
    if tests_dir.is_dir():
        for p in tests_dir.rglob("*.rs"):
            if p.is_file():
                test_only.add(p.resolve())

    src_dir = crate_dir / "src"
    if not src_dir.is_dir():
        return test_only

    crate_roots = _crate_root_files(crate_dir)
    incoming_decls: dict[Path, list[tuple[Path, bool]]] = {}
    non_test_includes: set[Path] = set()

    for rs_file in sorted(src_dir.rglob("*.rs")):
        if not rs_file.is_file():
            continue
        parent = rs_file.resolve()
        text = parent.read_text(encoding="utf-8", errors="replace")
        ext_mods, includes = _parse_rs_module_refs(text)

        for mod_ident, is_cfg_test, path_attr, inline_chain in ext_mods:
            for target in _resolve_mod_targets(
                parent, crate_roots, mod_ident, path_attr, inline_chain
            ):
                incoming_decls.setdefault(target, []).append((parent, is_cfg_test))

        for inc_rel in includes:
            non_test_includes.add((parent.parent / inc_rel).resolve())

    src_test_only: set[Path] = set()
    changed = True
    while changed:
        changed = False
        for target, decls in incoming_decls.items():
            if target in src_test_only or target in crate_roots or target in non_test_includes:
                continue
            if decls and all(
                is_cfg_test or parent in src_test_only for parent, is_cfg_test in decls
            ):
                src_test_only.add(target)
                changed = True

    test_only.update(src_test_only)
    return test_only


def iter_target_files(args: list[str], root: Path = ROOT) -> list[Path]:
    resolved_root = root.resolve()
    if not args:
        candidates = [resolved_root]
    else:
        candidates = []
        for raw in args:
            p = Path(raw)
            if not p.is_absolute():
                p = resolved_root / p
            if not p.exists():
                raise FileNotFoundError(f"Path not found: {raw}")
            candidates.append(p.resolve())

    seen: set[Path] = set()
    files: list[Path] = []
    for cand in candidates:
        paths = [cand] if cand.is_file() else sorted(cand.rglob("*"))
        for path in paths:
            if not path.is_file() or path in seen:
                continue
            try:
                rel = path.relative_to(resolved_root)
            except ValueError:
                continue
            if any(part in SKIP_DIRS for part in rel.parts):
                continue
            if path.suffix.lower() in BINARY_SUFFIXES:
                continue
            if rel == Path("tools/check_style.py"):
                continue
            seen.add(path)
            files.append(path)
    return sorted(files)


def check_files(
    files: list[Path], root: Path = ROOT
) -> tuple[list[str], int, str]:
    """Run non-test line-count and repo hygiene checks over `files`."""
    resolved_root = root.resolve()
    crate_test_cache: dict[Path, set[Path]] = {}
    errors: list[str] = []
    max_seen_rs = 0
    max_seen_file = ""

    for path in files:
        resolved = path.resolve()
        rel = resolved.relative_to(resolved_root)
        text = resolved.read_text(encoding="utf-8", errors="replace")

        if resolved.suffix == ".rs":
            is_test_only = False
            crate_dir = find_crate_dir(resolved, resolved_root)
            if crate_dir is not None:
                if crate_dir not in crate_test_cache:
                    crate_test_cache[crate_dir] = build_test_only_rs_set(crate_dir)
                is_test_only = resolved in crate_test_cache[crate_dir]

            if not is_test_only:
                non_test_lines = count_non_test_rs_lines(text)
                if non_test_lines > max_seen_rs:
                    max_seen_rs = non_test_lines
                    max_seen_file = str(rel)
                if non_test_lines > MAX_NON_TEST_RS_LINES:
                    errors.append(
                        f"{rel}: {non_test_lines} non-test lines exceeds limit ({MAX_NON_TEST_RS_LINES})"
                    )

        for lineno, line in enumerate(text.splitlines(), start=1):
            for label, pat in FORBIDDEN_PATTERNS:
                m = pat.search(line)
                if m:
                    errors.append(
                        f"{rel}:{lineno}: forbidden {label} matched {m.group(0)!r}"
                    )

    return errors, max_seen_rs, max_seen_file


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        files = iter_target_files(args, root=root)
    except FileNotFoundError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    errors, max_seen_rs, max_seen_file = check_files(files, root=root)

    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    scope = ", ".join(args) if args else "full repo"
    detail = f", max .rs non-test={max_seen_rs} ({max_seen_file})" if max_seen_file else ""
    print(
        f"[OK] Accord style & hygiene check passed ({len(files)} files in {scope}, "
        f"all .rs <= {MAX_NON_TEST_RS_LINES} non-test lines{detail})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
