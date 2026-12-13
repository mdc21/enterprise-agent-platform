"""Thin CLI alias `it-crm` delegating to registry-driven `agentctl` (Phase 4 Wave A — Item A1)."""

from __future__ import annotations

import sys

from eval_framework.agentctl import main as agentctl_main


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        return agentctl_main(["--help"])
    sub = args[0]
    if sub in {"run", "benchmark", "fix", "rollback", "ci-gate", "aa-check", "drift-check"}:
        return agentctl_main([sub, "it_crm_agent", *args[1:]])
    return agentctl_main(args)


if __name__ == "__main__":
    sys.exit(main())
