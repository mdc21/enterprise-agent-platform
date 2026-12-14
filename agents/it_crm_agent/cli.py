"""Thin CLI alias `it-crm` delegating to registry-driven `agentctl` (Phase 4 Wave D — Item D6)."""

from __future__ import annotations

import sys

from eval_framework.agentctl import main as agentctl_main

_AGENT_SCOPED_SUBS: frozenset[str] = frozenset(
    {
        "ingest",
        "query",
        "run",
        "benchmark",
        "fix",
        "regressions",
        "calibrate",
        "promote",
        "rollback",
        "verify-audit",
        "verify-audit-chain",
        "ci-gate",
        "aa-check",
        "drift-check",
    }
)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        return agentctl_main(["--help"])
    # Preserve global flags like --store-dir before subcommand
    prefix: list[str] = []
    idx = 0
    while idx < len(args) and args[idx].startswith("--"):
        prefix.append(args[idx])
        if idx + 1 < len(args) and not args[idx + 1].startswith("-"):
            prefix.append(args[idx + 1])
            idx += 2
        else:
            idx += 1
    if idx < len(args) and args[idx] in _AGENT_SCOPED_SUBS:
        sub = args[idx]
        rest = args[idx + 1 :]
        if sub in {"verify-audit", "verify-audit-chain"}:
            return agentctl_main([*prefix, sub, *rest])
        return agentctl_main([*prefix, sub, "it_crm_agent", *rest])
    return agentctl_main(args)


if __name__ == "__main__":
    sys.exit(main())
