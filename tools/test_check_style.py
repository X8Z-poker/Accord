#!/usr/bin/env python3
"""Unit tests for `tools/check_style.py` crate-scoped test-only graph detection."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_boundaries  # noqa: E402
import check_style  # noqa: E402

REPO_ROOT = TOOLS_DIR.parent


def _filler_rs(lines: int, header: str = "//! Test fixture.") -> str:
    body = [header] + [f"pub const C_{i}: usize = {i};" for i in range(lines)]
    return "\n".join(body) + "\n"


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


class TestCheckStyleRealRepo(unittest.TestCase):
    def test_real_repo_test_only_files_detected(self) -> None:
        cli_dir = REPO_ROOT / "crates" / "accord-cli"
        test_only = check_style.build_test_only_rs_set(cli_dir)

        expected_test_only = [
            cli_dir / "src" / "gateway_tests.rs",
            cli_dir / "src" / "ux_e2e_tests.rs",
            cli_dir / "src" / "cluster_backend.rs",
            cli_dir / "src" / "rel_cli_e2e_tests.rs",
            cli_dir / "src" / "cli_e2e_tests.rs",
            cli_dir / "tests" / "cli_bin_tests.rs",
        ]
        for path in expected_test_only:
            self.assertIn(path.resolve(), test_only, f"expected test-only: {path}")

        expected_prod = [
            cli_dir / "src" / "main.rs",
            cli_dir / "src" / "run_state.rs",
            cli_dir / "src" / "run_state_types.rs",
            cli_dir / "src" / "gateway" / "mod.rs",
            cli_dir / "src" / "gateway" / "http.rs",
        ]
        for path in expected_prod:
            self.assertNotIn(path.resolve(), test_only, f"expected production: {path}")

    def test_real_repo_integration_tests_in_other_crates(self) -> None:
        for crate_name, rel_test in (
            ("accord-gguf", "tests/fuzz_smoke.rs"),
            ("accord-wire", "tests/fuzz_smoke.rs"),
        ):
            crate_dir = REPO_ROOT / "crates" / crate_name
            test_only = check_style.build_test_only_rs_set(crate_dir)
            self.assertIn((crate_dir / rel_test).resolve(), test_only)

    def test_single_file_cli_invocation_on_gateway_tests(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                str(TOOLS_DIR / "check_style.py"),
                "crates/accord-cli/src/gateway_tests.rs",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertNotIn("gateway_tests.rs)", proc.stdout)


class TestCheckStyleSynthetic(unittest.TestCase):
    def _make_crate(self, tmp: Path) -> Path:
        crate_dir = tmp / "crates" / "demo"
        _write(
            crate_dir / "Cargo.toml",
            '[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2024"\n',
        )
        return crate_dir

    def test_unguarded_prod_tests_over_800_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            crate = self._make_crate(root)
            _write(crate / "src" / "lib.rs", "//! Root.\nmod prod_tests;\n")
            _write(crate / "src" / "prod_tests.rs", _filler_rs(850))

            files = check_style.iter_target_files([], root=root)
            errors, _, _ = check_style.check_files(files, root=root)
            self.assertTrue(
                any("prod_tests.rs" in e and "exceeds limit" in e for e in errors),
                f"expected 800-line failure for unguarded prod_tests.rs, got: {errors}",
            )

    def test_dual_included_module_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            crate = self._make_crate(root)
            _write(
                crate / "src" / "lib.rs",
                "//! Root.\n#[cfg(test)]\nmod shared;\nmod other;\n",
            )
            _write(
                crate / "src" / "other.rs",
                '//! Prod caller.\n#[path = "shared.rs"]\nmod prod_alias;\n',
            )
            _write(crate / "src" / "shared.rs", _filler_rs(850))

            files = check_style.iter_target_files([], root=root)
            errors, _, _ = check_style.check_files(files, root=root)
            self.assertTrue(
                any("shared.rs" in e and "exceeds limit" in e for e in errors),
                f"expected 800-line failure for dual-included module, got: {errors}",
            )

    def test_non_test_include_macro_prevents_test_only_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            crate = self._make_crate(root)
            _write(
                crate / "src" / "lib.rs",
                '//! Root.\n#[cfg(test)]\nmod inc_mod;\ninclude!("inc_mod.rs");\n',
            )
            _write(crate / "src" / "inc_mod.rs", _filler_rs(850))

            files = check_style.iter_target_files([], root=root)
            errors, _, _ = check_style.check_files(files, root=root)
            self.assertTrue(
                any("inc_mod.rs" in e and "exceeds limit" in e for e in errors),
                f"expected failure for non-test include!() target, got: {errors}",
            )

    def test_single_file_invocation_discovers_parent_cfg_test_and_multi_attr(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            crate = self._make_crate(root)
            _write(
                crate / "src" / "lib.rs",
                (
                    "//! Root.\n"
                    "#[cfg(test)]\n"
                    "#[allow(dead_code)]\n"
                    '#[path = "custom_helper.rs"]\n'
                    "pub(crate) mod helper;\n"
                ),
            )
            helper = _write(
                crate / "src" / "custom_helper.rs",
                "mod nested_child;\n" + _filler_rs(900),
            )
            nested = _write(
                crate / "src" / "custom_helper" / "nested_child.rs",
                _filler_rs(900),
            )

            # Single-file check on direct cfg(test) child and transitive nested child.
            for target in (helper, nested):
                rel = target.relative_to(root).as_posix()
                files = check_style.iter_target_files([rel], root=root)
                errors, max_seen, _ = check_style.check_files(files, root=root)
                self.assertEqual(errors, [], f"unexpected errors for {rel}: {errors}")
                self.assertEqual(max_seen, 0)

    def test_crate_roots_are_never_test_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            crate = self._make_crate(root)
            _write(crate / "src" / "lib.rs", _filler_rs(850))
            _write(crate / "src" / "bin" / "tool.rs", _filler_rs(850))

            files = check_style.iter_target_files([], root=root)
            errors, _, _ = check_style.check_files(files, root=root)
            self.assertTrue(any("lib.rs" in e for e in errors), f"got: {errors}")
            self.assertTrue(any("tool.rs" in e for e in errors), f"got: {errors}")

    def test_cfg_any_windows_test_is_not_test_only_but_cfg_all_is(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            crate = self._make_crate(root)
            _write(
                crate / "src" / "lib.rs",
                (
                    "//! Root.\n"
                    "#[cfg(any(windows, test))]\n"
                    "mod win_prod;\n"
                    "#[cfg(all(test, unix))]\n"
                    "mod unix_test_only;\n"
                ),
            )
            _write(crate / "src" / "win_prod.rs", _filler_rs(850))
            _write(crate / "src" / "unix_test_only.rs", _filler_rs(850))

            files = check_style.iter_target_files([], root=root)
            errors, _, _ = check_style.check_files(files, root=root)
            self.assertTrue(any("win_prod.rs" in e for e in errors), f"got: {errors}")
            self.assertFalse(any("unix_test_only.rs" in e for e in errors), f"got: {errors}")

    def test_comments_and_strings_cannot_spoof_cfg_test(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            crate = self._make_crate(root)
            _write(
                crate / "src" / "lib.rs",
                (
                    "//! Root.\n"
                    "// #[cfg(test)]\n"
                    "mod spoof_line;\n"
                    "/* #[cfg(test)] /* nested */ */\n"
                    "mod spoof_block;\n"
                    'const S: &str = r#"#[cfg(test)] mod spoof_str;"#;\n'
                    "mod spoof_str;\n"
                ),
            )
            _write(crate / "src" / "spoof_line.rs", _filler_rs(850))
            _write(crate / "src" / "spoof_block.rs", _filler_rs(850))
            _write(crate / "src" / "spoof_str.rs", _filler_rs(850))

            files = check_style.iter_target_files([], root=root)
            errors, _, _ = check_style.check_files(files, root=root)
            for name in ("spoof_line.rs", "spoof_block.rs", "spoof_str.rs"):
                self.assertTrue(
                    any(name in e and "exceeds limit" in e for e in errors),
                    f"expected {name} to fail 800-line limit, got: {errors}",
                )

    def test_forbidden_pattern_in_test_only_and_integration_test_still_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            crate = self._make_crate(root)
            _write(crate / "src" / "lib.rs", "//! Root.\n#[cfg(test)]\nmod leaked_tests;\n")
            # Build forbidden sample strings dynamically so this test file stays hygiene-clean.
            fake_lan_ip = ".".join(["192", "168", "1", "42"])
            fake_home = "/".join(["C:", "Users", "demo_person", "file.txt"])
            _write(
                crate / "src" / "leaked_tests.rs",
                f'//! Test.\nconst IP: &str = "{fake_lan_ip}";\n' + _filler_rs(900),
            )
            _write(
                crate / "tests" / "it_leak.rs",
                f'//! Integration test.\nconst P: &str = "{fake_home}";\n' + _filler_rs(900),
            )

            files = check_style.iter_target_files([], root=root)
            errors, _, _ = check_style.check_files(files, root=root)
            self.assertTrue(
                any("leaked_tests.rs" in e and "forbidden" in e for e in errors),
                f"expected forbidden pattern failure in test-only module, got: {errors}",
            )
            self.assertTrue(
                any("it_leak.rs" in e and "forbidden" in e for e in errors),
                f"expected forbidden pattern failure in integration test, got: {errors}",
            )
            self.assertFalse(
                any("exceeds limit" in e for e in errors),
                f"test-only files should skip line-count check only, got: {errors}",
            )


class TestCheckBoundariesSynthetic(unittest.TestCase):
    def _make_minimal_workspace(self, root: Path) -> None:
        _write(
            root / "Cargo.toml",
            (
                "[workspace]\n"
                'members = ["crates/accord-wire", "crates/accord-config"]\n'
                "[workspace.dependencies]\n"
                'anyhow = "1"\n'
            ),
        )
        _write(
            root / "crates" / "accord-wire" / "Cargo.toml",
            (
                "[package]\n"
                'name = "accord-wire"\n'
                'version = "0.6.0"\n'
                "[dependencies]\n"
                "anyhow.workspace = true\n"
            ),
        )
        _write(
            root / "crates" / "accord-wire" / "src" / "lib.rs",
            "//! Wire root.\npub fn ok() {}\n",
        )
        _write(
            root / "crates" / "accord-config" / "Cargo.toml",
            (
                "[package]\n"
                'name = "accord-config"\n'
                'version = "0.6.0"\n'
                "[dependencies]\n"
                "anyhow.workspace = true\n"
            ),
        )
        _write(
            root / "crates" / "accord-config" / "src" / "lib.rs",
            "//! Config root.\nmod schema;\n",
        )

    def test_module_prefix_neutrality_survives_directory_split_and_ratchets(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
            check_boundaries.ENGINE_NEUTRALITY_DEBT,
            {"crates/accord-config/src/schema": 3},
            clear=True,
        ), mock.patch.dict(
            check_boundaries.SHRINK_ONLY_OVER_500_DEBT,
            {"crates/accord-config/src/schema.rs": 674},
            clear=True,
        ):
            root = Path(td)
            self._make_minimal_workspace(root)
            marker = "// accord-engine-strata"
            _write(
                root / "crates" / "accord-config" / "src" / "schema" / "mod.rs",
                f"#![allow(dead_code)]\n//! Schema.\n{marker}\nmod normalized;\n",
            )
            _write(
                root / "crates" / "accord-config" / "src" / "schema" / "normalized.rs",
                f"//! Norm.\n{marker}\n{marker}\n",
            )

            self.assertEqual(check_boundaries.check_crate_dag_and_deps(root), [])
            errs, _, _ = check_boundaries.check_source_contracts(root, strict_stale=False)
            self.assertEqual(errs, [], f"expected split/shrunk debt to pass default mode: {errs}")

            strict_errs, _, _ = check_boundaries.check_source_contracts(root, strict_stale=True)
            self.assertTrue(any("SHRINK_ONLY_OVER_500_DEBT" in e for e in strict_errs))
            self.assertFalse(
                any(
                    "ENGINE_NEUTRALITY_DEBT['crates/accord-config/src/schema']" in e
                    for e in strict_errs
                ),
                f"schema module prefix should still match 3/3: {strict_errs}",
            )

            # Growing debt past cap (4 > 3) fails even in default mode.
            _write(
                root / "crates" / "accord-config" / "src" / "schema" / "normalized.rs",
                f"//! Norm.\n{marker}\n{marker}\n{marker}\n",
            )
            grow_errs, _, _ = check_boundaries.check_source_contracts(root, strict_stale=False)
            self.assertTrue(
                any("ENGINE_NEUTRALITY_DEBT" in e and "exceeds cap" in e for e in grow_errs),
                f"expected neutrality growth error, got: {grow_errs}",
            )

    def test_dag_external_deps_docstrings_and_500_line_growth_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
            check_boundaries.SHRINK_ONLY_OVER_500_DEBT,
            {"crates/accord-config/src/schema.rs": 674},
            clear=True,
        ):
            root = Path(td)
            self._make_minimal_workspace(root)

            # Missing leading //! fails.
            _write(root / "crates" / "accord-wire" / "src" / "lib.rs", "pub fn no_doc() {}\n")
            errs, _, _ = check_boundaries.check_source_contracts(root, strict_stale=False)
            self.assertTrue(any("missing leading" in e for e in errs), f"got: {errs}")

            # Forbidden upper-layer source import in accord-wire fails.
            _write(
                root / "crates" / "accord-wire" / "src" / "lib.rs",
                "//! Wire.\nuse accord_cli::foo;\n",
            )
            errs, _, _ = check_boundaries.check_source_contracts(root, strict_stale=False)
            self.assertTrue(any("forbidden reference" in e for e in errs), f"got: {errs}")

            # New >500L production file fails default mode.
            _write(root / "crates" / "accord-wire" / "src" / "lib.rs", _filler_rs(505))
            errs, _, _ = check_boundaries.check_source_contracts(root, strict_stale=False)
            self.assertTrue(any("exceeds soft limit (500)" in e for e in errs), f"got: {errs}")

            # Grandfathered >500L file growing past cap fails default mode.
            _write(root / "crates" / "accord-config" / "src" / "schema.rs", _filler_rs(680))
            errs, _, _ = check_boundaries.check_source_contracts(root, strict_stale=False)
            self.assertTrue(
                any("grew above shrink-only cap (674)" in e for e in errs),
                f"got: {errs}",
            )

            # Forbidden DAG edge and unapproved external dep fail.
            _write(
                root / "crates" / "accord-wire" / "Cargo.toml",
                (
                    "[package]\n"
                    'name = "accord-wire"\n'
                    'version = "0.6.0"\n'
                    "[dependencies]\n"
                    'accord-config = { path = "../accord-config" }\n'
                    'rand = "0.8"\n'
                ),
            )
            dag_errs = check_boundaries.check_crate_dag_and_deps(root)
            self.assertTrue(
                any("forbidden workspace dependency" in e for e in dag_errs),
                f"got: {dag_errs}",
            )
            self.assertTrue(
                any("unapproved external dependency" in e for e in dag_errs),
                f"got: {dag_errs}",
            )


if __name__ == "__main__":
    unittest.main()
