"""Core CLI for eval-framework (zero domain or UI dependencies).

Commands:
- `eval-framework verify-audit-chain [--store-dir .eval_store]`
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from eval_framework.trace_store import SQLiteTraceStore


def cmd_verify_audit_chain(args: argparse.Namespace) -> int:
    store = SQLiteTraceStore(args.store_dir)
    result = store.verify_audit_chain()
    print(json.dumps(result.model_dump(mode="json"), indent=2))
    return 0 if result.valid else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval-framework",
        description="Reusable Enterprise Agent Evaluation Framework CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser(
        "verify-audit-chain",
        help="Cryptographically verify SQLite audit_events and audit_trail.jsonl hash chain.",
    )
    p_verify.add_argument(
        "--store-dir",
        default=os.getenv("EVAL_STORE_DIR", ".eval_store"),
        help="Directory containing eval_platform.db and audit_trail.jsonl.",
    )
    p_verify.set_defaults(func=cmd_verify_audit_chain)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
