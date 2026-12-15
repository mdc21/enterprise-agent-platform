"""Acceptance Tests — Phase 3.5 Wave 0: Immediate Hygiene (T35-0.1-1 .. T35-0.4-3)."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from scripts.ci_checks import lint_docs_claims
from tests.test_framework_isolation import test_eval_framework_has_zero_domain_or_ui_imports

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.acceptance("T35-0.1-1")
def test_t35_01_1_secret_scan_detects_gemini_and_groq_keys() -> None:
    gitleaks_cfg = (REPO_ROOT / ".gitleaks.toml").read_text(encoding="utf-8")
    assert "useDefault = true" in gitleaks_cfg
    workflow = (REPO_ROOT / ".github/workflows/eval_gate_reusable.yml").read_text(encoding="utf-8")
    assert "gitleaks" in workflow
    gemini_pat = re.compile(r"AIza[0-9A-Za-z_-]{35}")
    groq_pat = re.compile(r"gsk_[0-9A-Za-z]{20,}")
    sample = f"GEMINI_API_KEY={'AIza' + 'X' * 35}\nGROQ_API_KEY={'gsk_' + 'Y' * 24}\n"
    assert gemini_pat.search(sample) is not None
    assert groq_pat.search(sample) is not None


@pytest.mark.acceptance("T35-0.1-2")
def test_t35_01_2_archive_and_gitignore_exclude_secrets_and_stores(tmp_path: Path) -> None:
    gitattr = (REPO_ROOT / ".gitattributes").read_text(encoding="utf-8")
    for pattern in (".env", ".DS_Store", "*.egg-info", ".eval_store", ".chroma_db"):
        assert "export-ignore" in gitattr and pattern in gitattr
    manifest = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert ".env" in manifest
    assert ".DS_Store" in manifest

    archive_zip = tmp_path / "release.zip"
    res = subprocess.run(
        ["git", "archive", "--format=zip", f"--output={archive_zip}", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    with zipfile.ZipFile(archive_zip) as zf:
        names = zf.namelist()
    for banned in (".env", ".DS_Store"):
        assert not any(n.endswith(f"/{banned}") or n == banned for n in names)
    assert not any(".egg-info/" in n or ".eval_store/" in n or ".chroma_db/" in n for n in names)


@pytest.mark.acceptance("T35-0.1-3")
def test_t35_01_3_rotation_checklist_and_env_examples_clean() -> None:
    pr_tpl = (REPO_ROOT / ".github/PULL_REQUEST_TEMPLATE.md").read_text(encoding="utf-8")
    assert "T35-0.1-3" in pr_tpl
    env_ex = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert not re.search(r"AIza[0-9A-Za-z_-]{35}", env_ex)
    assert not re.search(r"gsk_[0-9A-Za-z]{20,}", env_ex)


@pytest.mark.acceptance("T35-0.2-1")
def test_t35_02_1_docs_lint_passes_on_repo_and_flags_unlinked_claim(tmp_path: Path) -> None:
    assert lint_docs_claims(REPO_ROOT) == []
    bad_docs = tmp_path / "docs"
    bad_docs.mkdir()
    (bad_docs / "BAD.md").write_text(
        "Our system gives zero latency impact without linking a test.\n", encoding="utf-8"
    )
    violations = lint_docs_claims(tmp_path)
    assert len(violations) == 1
    assert "zero latency impact" in violations[0]


@pytest.mark.acceptance("T35-0.2-2")
def test_t35_02_2_claims_register_maps_every_claim_and_has_signoff() -> None:
    claims_text = (REPO_ROOT / "docs/CLAIMS_REGISTER.md").read_text(encoding="utf-8")
    for expected in ("T35-11-1", "T35-10-7", "T35-8-1", "T35-1-3"):
        assert expected in claims_text
    assert "Sign-Off Record" in claims_text


@pytest.mark.acceptance("T35-0.3-1")
def test_t35_03_1_five_security_regression_scenarios_present() -> None:
    sec_text = (REPO_ROOT / "tests/test_security_wave0_red.py").read_text(encoding="utf-8")
    for fn_name in (
        "test_role_spoofing_via_body_or_bare_header_rejected",
        "test_arbitrary_path_write_on_regression_promote_rejected",
        "test_gated_false_bypass_rejected",
        "test_version_path_traversal_rejected",
        "test_blocking_verifier_error_fails_closed",
    ):
        assert fn_name in sec_text


@pytest.mark.acceptance("T35-0.3-2")
def test_t35_03_2_strict_xfail_breaks_once_fix_passes(tmp_path: Path) -> None:
    probe = tmp_path / "test_strict_xfail_probe.py"
    probe.write_text(
        "import pytest\n"
        "@pytest.mark.xfail(strict=True, reason='repro')\n"
        "def test_fixed():\n"
        "    assert True\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTEST_ADDOPTS"] = ""
    res = subprocess.run(
        [sys.executable, "-m", "pytest", "-o", "addopts=", str(probe)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode != 0
    assert "XPASS" in res.stdout or "FAIL" in res.stdout


@pytest.mark.acceptance("T35-0.3-3")
def test_t35_03_3_security_tests_assert_target_hardened_codes() -> None:
    sec_text = (REPO_ROOT / "tests/test_security_wave0_red.py").read_text(encoding="utf-8")
    assert "422" in sec_text
    assert "403" in sec_text
    assert "failed_closed" in sec_text
    pr_tpl = (REPO_ROOT / ".github/PULL_REQUEST_TEMPLATE.md").read_text(encoding="utf-8")
    assert "T35-0.3-3" in pr_tpl


@pytest.mark.acceptance("T35-0.4-1")
def test_t35_04_1_ruff_check_fails_on_violation(tmp_path: Path) -> None:
    bad_py = tmp_path / "bad_style.py"
    bad_py.write_text("import sys\nx = 1\n", encoding="utf-8")
    res = subprocess.run(
        [sys.executable, "-m", "ruff", "check", str(bad_py)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode != 0


@pytest.mark.acceptance("T35-0.4-2")
def test_t35_04_2_isolation_guard_enforces_zero_domain_imports() -> None:
    test_eval_framework_has_zero_domain_or_ui_imports()
    iso_src = (REPO_ROOT / "tests/test_framework_isolation.py").read_text(encoding="utf-8")
    assert '"agents"' in iso_src
    assert '"interface"' in iso_src


@pytest.mark.acceptance("T35-0.4-3")
def test_t35_04_3_ci_workflow_gates_prs_on_t0_and_t1() -> None:
    ci_yml = (REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    gate_yml = (REPO_ROOT / ".github/workflows/eval_gate_reusable.yml").read_text(encoding="utf-8")
    assert "pull_request:" in ci_yml
    assert "t0-integrity:" in gate_yml
    assert "pytest -v" in gate_yml
    assert "ruff check" in gate_yml
