"""Architectural guard: packages/eval_framework must have zero domain or web-framework coupling."""

from __future__ import annotations

import ast
from pathlib import Path

FORBIDDEN_ROOT_IMPORTS: frozenset[str] = frozenset(
    {
        "agents",
        "interface",
        "chromadb",
        "rank_bm25",
        "fastapi",
        "starlette",
        "uvicorn",
        "langgraph",
    }
)


def test_eval_framework_has_zero_domain_or_ui_imports():
    framework_root = Path(__file__).resolve().parent.parent / "packages" / "eval_framework"
    py_files = sorted(framework_root.rglob("*.py"))
    assert py_files, "Expected Python modules under packages/eval_framework/"

    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(framework_root.parent.parent).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in FORBIDDEN_ROOT_IMPORTS:
                        violations.append(f"{rel}:{node.lineno} imports forbidden '{alias.name}'")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_ROOT_IMPORTS:
                    violations.append(f"{rel}:{node.lineno} imports from forbidden '{node.module}'")

    assert not violations, "eval_framework isolation violated:\n" + "\n".join(violations)
