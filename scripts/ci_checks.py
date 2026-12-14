"""CI Integrity & Promotion Gate Helpers (Phase 4 Wave A — Item A3).

Subcommands:
- `bundle-immutability`      Rejects modification/deletion of existing immutable versions/vN/ files.
- `protected-files-check`    Flags changes to protected policy/auth/gate files requiring CODEOWNERS review.
- `discover-affected-agents` Dynamically resolves registered agents touched by a PR via AgentRegistry.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from eval_framework.registry import AgentRegistry

TEST_ID_RE = re.compile(r"\bT(?:35|4)-[A-Za-z0-9.]+-\d+\b")
GUARDED_DOC_CLAIMS: tuple[str, ...] = (
    "tamper-evident",
    "zero latency impact",
    "proven promotion",
    "rbac propagation",
)
IMMUTABLE_VERSION_RE = re.compile(r"^agents/[^/]+/versions/v\d+/")
PROTECTED_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^agents/[^/]+/versions/v\d+/policy/"),
    re.compile(r"^agents/[^/]+/active\.yaml$"),
    re.compile(r"^packages/eval_framework/(auth|statistical_gate|version_registry)\.py$"),
    re.compile(r"^\.github/CODEOWNERS$"),
    re.compile(r"^\.github/workflows/"),
)


def git_diff_name_status(base_ref: str, head_ref: str = "HEAD") -> list[tuple[str, str]]:
    """Return list of (status_code, path) from `git diff --name-status base...head`."""
    res = subprocess.run(
        ["git", "diff", "--name-status", f"{base_ref}...{head_ref}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        # Fallback for shallow checkouts or single-commit branches
        res = subprocess.run(
            ["git", "diff", "--name-status", "HEAD~1", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    entries: list[tuple[str, str]] = []
    for line in res.stdout.splitlines():
        parts = line.strip().split("\t")
        if len(parts) >= 2:
            status = parts[0].strip()
            path = parts[-1].strip()
            entries.append((status, path))
    return entries


def lint_docs_claims(root: Path | None = None) -> list[str]:
    """Fail if guarded claims appear in README or docs/ without a linked acceptance test ID (T35-0.2-1)."""
    repo_root = (root or Path.cwd()).resolve()
    targets: list[Path] = []
    readme = repo_root / "README.md"
    if readme.exists():
        targets.append(readme)
    docs_dir = repo_root / "docs"
    if docs_dir.is_dir():
        targets.extend(sorted(docs_dir.glob("*.md")))

    violations: list[str] = []
    for path in targets:
        rel = path.relative_to(repo_root).as_posix()
        if rel in {"docs/ACCEPTANCE_TEST_PLAN.md", "docs/CLAIMS_REGISTER.md"}:
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            lower = line.lower()
            for claim in GUARDED_DOC_CLAIMS:
                if claim in lower and not TEST_ID_RE.search(line):
                    violations.append(
                        f"{rel}:{lineno}: unlinked guarded claim '{claim}' missing T35-*/T4-* test ID."
                    )
    return violations


def check_bundle_immutability(changes: list[tuple[str, str]]) -> list[str]:
    """Return violations where any existing immutable versions/vN/ file was modified or deleted."""
    violations: list[str] = []
    for status, path in changes:
        if not IMMUTABLE_VERSION_RE.match(path):
            continue
        # Adding brand-new files ('A') in a newly allocated versions/vN+1/ is allowed;
        # modifying ('M'), deleting ('D'), or renaming ('R*') existing version files is forbidden!
        if not status.startswith("A"):
            violations.append(
                f"Immutability violation ({status}): existing immutable version file '{path}' cannot be modified."
            )
    return violations


def detect_protected_file_changes(changes: list[tuple[str, str]]) -> list[str]:
    """Return list of changed paths matching protected security/policy/evaluator patterns."""
    matched: list[str] = []
    for _status, path in changes:
        if any(pat.match(path) for pat in PROTECTED_PATH_PATTERNS):
            matched.append(path)
    return sorted(set(matched))


def discover_affected_agents(
    changes: list[tuple[str, str]],
    *,
    registry: AgentRegistry | None = None,
) -> list[str]:
    """Resolve registered agents affected by a diff (driven strictly by AgentRegistry)."""
    reg = registry or AgentRegistry()
    all_ids = reg.list_ids()
    if any(p.startswith("packages/eval_framework/") for _, p in changes):
        return all_ids

    affected: set[str] = set()
    for _, path in changes:
        for plugin in reg.list_plugins():
            try:
                rel = plugin.agent_dir.resolve().relative_to(Path.cwd().resolve()).as_posix()
            except ValueError:
                rel = f"agents/{plugin.agent_id}"
            if path.startswith((rel + "/", f"agents/{plugin.agent_id}/")):
                affected.add(plugin.agent_id)
    return sorted(affected)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 4 Wave A CI safety checks")
    parser.add_argument("--base-ref", default="origin/main")
    parser.add_argument("--head-ref", default="HEAD")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("bundle-immutability")
    sub.add_parser("protected-files-check")
    sub.add_parser("discover-affected-agents")
    sub.add_parser("docs-lint")

    args = parser.parse_args(argv)
    if args.command == "docs-lint":
        violations = lint_docs_claims()
        print(json.dumps({"ok": not violations, "violations": violations}, indent=2))
        return 1 if violations else 0

    changes = git_diff_name_status(args.base_ref, args.head_ref)

    if args.command == "bundle-immutability":
        violations = check_bundle_immutability(changes)
        print(json.dumps({"ok": not violations, "violations": violations}, indent=2))
        return 1 if violations else 0

    if args.command == "protected-files-check":
        protected = detect_protected_file_changes(changes)
        print(
            json.dumps(
                {
                    "protected_files_changed": protected,
                    "requires_codeowners_review": bool(protected),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "discover-affected-agents":
        affected = discover_affected_agents(changes)
        print(json.dumps({"agents": affected}))
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
