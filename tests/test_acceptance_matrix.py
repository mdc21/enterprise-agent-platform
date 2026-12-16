"""Meta-test enforcing 1-to-1 alignment between docs/ACCEPTANCE_TEST_PLAN.md (221 IDs) and tests."""

from __future__ import annotations

from pathlib import Path

from scripts.generate_acceptance_matrix import build_acceptance_matrix

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_acceptance_matrix_complete_unique_and_zero_skips() -> None:
    matrix = build_acceptance_matrix()
    assert matrix["phase35_count"] == 104
    assert matrix["phase4_count"] == 117
    assert matrix["phase5_count"] == 231
    assert matrix["total_plan_ids"] == 221
    assert matrix["missing_ids"] == [], f"Plan IDs missing tests: {matrix['missing_ids']}"
    assert matrix["missing_phase5_ids"] == [], (
        f"Phase 5 Plan IDs missing tests: {matrix['missing_phase5_ids']}"
    )
    assert matrix["duplicate_ids"] == [], f"Duplicate test IDs: {matrix['duplicate_ids']}"
    assert matrix["unknown_ids"] == [], f"Unknown test IDs not in plan: {matrix['unknown_ids']}"
    assert matrix["skipped_ids"] == [], f"Acceptance tests cannot use skip: {matrix['skipped_ids']}"


def test_acceptance_suite_never_imports_live_provider_sdks() -> None:
    for py in (REPO_ROOT / "tests/acceptance").rglob("*.py"):
        text = py.read_text(encoding="utf-8")
        assert "google.genai" not in text
        assert "api.groq.com" not in text
        assert "api.github.com" not in text
        assert "PARTNER_LIVE_SECRET" not in text
