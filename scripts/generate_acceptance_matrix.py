"""Generate & verify the 221-ID Acceptance Test Matrix from docs/ACCEPTANCE_TEST_PLAN.md.

Reads:
- Canonical plan IDs from `docs/ACCEPTANCE_TEST_PLAN.md`
- `@pytest.mark.acceptance("<ID>")` markers via AST inspection over `tests/`

Usage:
    .venv/bin/python scripts/generate_acceptance_matrix.py --output acceptance_matrix.json
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PLAN_BULLET_RE = re.compile(
    r"^\s*-\s*\*\*(T(?:35|4|5)-[A-Za-z0-9.]+-\d+)\s+\[([UIESCPM])\]\*\*\s*(.+)$"
)
REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class PlanEntry:
    test_id: str
    tag: str
    section: str
    description: str


@dataclass
class MarkedTest:
    test_id: str
    file: str
    function: str
    line: int
    has_skip_marker: bool = False


def parse_acceptance_plan(plan_path: Path | None = None) -> list[PlanEntry]:
    path = plan_path or (REPO_ROOT / "docs/ACCEPTANCE_TEST_PLAN.md")
    entries: list[PlanEntry] = []
    current_section = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(("## ", "### ")):
            current_section = line.lstrip("# ").strip()
            continue
        m = PLAN_BULLET_RE.match(line)
        if m:
            entries.append(
                PlanEntry(
                    test_id=m.group(1),
                    tag=m.group(2),
                    section=current_section,
                    description=m.group(3).strip(),
                )
            )
    return entries


def _extract_decorator_name(dec: ast.expr) -> str:
    node = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(node, ast.Attribute):
        return f"{_extract_decorator_name(node.value)}.{node.attr}"
    if isinstance(node, ast.Name):
        return node.id
    return ""


def collect_marked_acceptance_tests(tests_dir: Path | None = None) -> list[MarkedTest]:
    root = tests_dir or (REPO_ROOT / "tests")
    found: list[MarkedTest] = []
    for py_path in sorted(root.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        rel = py_path.relative_to(root.parent).as_posix()
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            acc_ids: list[str] = []
            has_skip = False
            for dec in node.decorator_list:
                dname = _extract_decorator_name(dec)
                if dname.endswith((".skip", ".skipif")):
                    has_skip = True
                if dname.endswith(".acceptance") and isinstance(dec, ast.Call) and dec.args:
                    arg0 = dec.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                        acc_ids.append(arg0.value)
            for aid in acc_ids:
                found.append(
                    MarkedTest(
                        test_id=aid,
                        file=rel,
                        function=node.name,
                        line=node.lineno,
                        has_skip_marker=has_skip,
                    )
                )
    return found


def build_acceptance_matrix(
    *,
    plan_path: Path | None = None,
    phase5_plan_path: Path | None = None,
    tests_dir: Path | None = None,
) -> dict[str, Any]:
    plan = parse_acceptance_plan(plan_path)
    p5_file = phase5_plan_path or (REPO_ROOT / "docs/PHASE5_ACCEPTANCE_TEST_PLAN.md")
    phase5_plan = parse_acceptance_plan(p5_file) if p5_file.exists() else []
    marked = collect_marked_acceptance_tests(tests_dir)

    plan_by_id = {e.test_id: e for e in plan}
    p5_plan_by_id = {e.test_id: e for e in phase5_plan}
    combined_plan_ids = set(plan_by_id) | set(p5_plan_by_id)

    tests_by_id: dict[str, list[MarkedTest]] = {}
    for mt in marked:
        tests_by_id.setdefault(mt.test_id, []).append(mt)

    missing_ids = [e.test_id for e in plan if e.test_id not in tests_by_id]
    missing_phase5_ids = [e.test_id for e in phase5_plan if e.test_id not in tests_by_id]
    duplicate_ids = sorted(tid for tid, items in tests_by_id.items() if len(items) > 1)
    unknown_ids = sorted(tid for tid in tests_by_id if tid not in combined_plan_ids)
    skipped_ids = sorted(mt.test_id for mt in marked if mt.has_skip_marker)

    matrix_rows = []
    for entry in plan + phase5_plan:
        matches = tests_by_id.get(entry.test_id, [])
        matrix_rows.append(
            {
                "test_id": entry.test_id,
                "tag": entry.tag,
                "section": entry.section,
                "file": matches[0].file if matches else None,
                "function": matches[0].function if matches else None,
                "count": len(matches),
                "skipped": any(m.has_skip_marker for m in matches),
            }
        )

    p35_4_marked = [m for m in marked if not m.test_id.startswith("T5-")]
    p5_marked = [m for m in marked if m.test_id.startswith("T5-")]

    return {
        "total_plan_ids": len(plan),
        "phase35_count": sum(1 for e in plan if e.test_id.startswith("T35-")),
        "phase4_count": sum(1 for e in plan if e.test_id.startswith("T4-")),
        "phase5_count": len(phase5_plan),
        "phase5_plan_ids": len(phase5_plan),
        "phase5_implemented_count": len(p5_marked),
        "total_marked_tests": len(p35_4_marked),
        "missing_ids": missing_ids,
        "missing_phase5_ids": missing_phase5_ids,
        "duplicate_ids": duplicate_ids,
        "unknown_ids": unknown_ids,
        "skipped_ids": skipped_ids,
        "rows": matrix_rows,
        "plan": [asdict(e) for e in plan],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate & verify Phase 3.5 / Phase 4 acceptance matrix.")
    parser.add_argument("--output", default=None, help="Optional JSON output file path.")
    args = parser.parse_args(argv)

    matrix = build_acceptance_matrix()
    summary = {k: v for k, v in matrix.items() if k not in {"rows", "plan"}}
    if args.output:
        Path(args.output).write_text(json.dumps(matrix, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    has_errors = any(
        [
            matrix["missing_ids"],
            matrix["missing_phase5_ids"],
            matrix["duplicate_ids"],
            matrix["unknown_ids"],
            matrix["skipped_ids"],
        ]
    )
    return 1 if has_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
