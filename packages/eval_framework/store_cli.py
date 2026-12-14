"""Store Management CLI, Environment Factory & SQLite -> Postgres Migrator (Phase 4 Wave B).

Provides:
- `build_trace_store_from_env()`: Zero-infra SQLite default; switches to `PostgresTraceStore`
  via `EVAL_STORE_BACKEND=postgres` (`EVAL_POSTGRES_DSN`, `EVAL_TENANT_ID`) and optionally
  wraps in `OutboxTraceStore` via `EVAL_OUTBOX_ENABLED=true`.
- `migrate_sqlite_to_postgres()`: Copies all operational tables (`trace_revisions`,
  `evaluations`, `regression_queue`, `calibration_queue`, `calibration_reviews`, `approvals`,
  `aa_calibrations`) and verbatim `audit_events` preserving `seq`/`prev_hash`/`payload_digest`/
  `hash`, then cryptographically verifies the migrated chain end-to-end.
- `eval-store` CLI (`migrate`, `retention`, `erase-user`, `verify-chain`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from eval_framework.outbox import DropPolicy, DurableOutboxSpool, OutboxTraceStore
from eval_framework.postgres_store import PostgresTraceStore
from eval_framework.schemas import MigrationReport, RetentionPolicy
from eval_framework.trace_store import (
    SQLiteTraceStore,
    TraceStore,
    compute_payload_digest,
)


def _env_truthy(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def build_trace_store_from_env(
    store_dir: Path | str | None = None,
) -> TraceStore:
    """Construct the active TraceStore purely from environment variables.

    Zero-infra stays the default: SQLite is used unless `EVAL_STORE_BACKEND=postgres`.
    """
    backend = os.getenv("EVAL_STORE_BACKEND", "sqlite").strip().lower()
    if backend == "postgres":
        dsn = os.getenv("EVAL_POSTGRES_DSN", "").strip()
        tenant_id = os.getenv("EVAL_TENANT_ID", "default").strip() or "default"
        downstream: TraceStore = PostgresTraceStore(dsn=dsn, tenant_id=tenant_id)
    elif backend == "sqlite":
        resolved_dir = Path(store_dir) if store_dir is not None else Path(
            os.getenv("EVAL_STORE_DIR", ".eval_store")
        )
        downstream = SQLiteTraceStore(resolved_dir)
    else:
        raise ValueError(
            f"Unsupported EVAL_STORE_BACKEND='{backend}'. Supported values: 'sqlite', 'postgres'."
        )

    if _env_truthy("EVAL_OUTBOX_ENABLED", "false"):
        outbox_dir = Path(os.getenv("EVAL_OUTBOX_DIR", ".eval_outbox"))
        max_entries = int(os.getenv("EVAL_OUTBOX_MAX_ENTRIES", "1000"))
        max_bytes = int(os.getenv("EVAL_OUTBOX_MAX_BYTES", str(10 * 1024 * 1024)))
        raw_policy = os.getenv("EVAL_OUTBOX_DROP_POLICY", "drop_oldest").strip().lower()
        drop_policy: DropPolicy = "drop_newest" if raw_policy == "drop_newest" else "drop_oldest"
        spool = DurableOutboxSpool(
            outbox_dir,
            max_entries=max_entries,
            max_bytes=max_bytes,
            drop_policy=drop_policy,
        )
        return OutboxTraceStore(downstream=downstream, spool=spool)

    return downstream


async def migrate_sqlite_to_postgres(
    source: SQLiteTraceStore,
    target: PostgresTraceStore,
) -> MigrationReport:
    """Migrate all operational rows and hash-chained audit events from SQLite to Postgres.

    Preserves exact `seq`, `timestamp`, `event_type`, `payload_json`, `payload_digest`,
    `prev_hash`, and `hash` so the migrated Postgres store passes end-to-end chain
    verification. Idempotent via `ON CONFLICT DO NOTHING`.
    """
    src_chain = source.verify_audit_chain()
    tenant = target.tenant_id

    traces_n = 0
    evals_n = 0
    regs_n = 0
    cals_n = 0
    cal_revs_n = 0
    approvals_n = 0
    aa_n = 0
    audit_n = 0

    with source._connect() as sconn:
        trace_rows = sconn.execute(
            "SELECT trace_id, revision, timestamp, agent_id, agent_version, environment, "
            "task_id, latency_ms, cost_usd, fallback_triggered, hitl_escalated, "
            "payload_json FROM trace_revisions ORDER BY timestamp ASC, revision ASC"
        ).fetchall()
        eval_rows = sconn.execute(
            "SELECT eval_id, trace_id, timestamp, agent_id, agent_version, stage, "
            "cumulative_reward, passed_all_blocking, payload_json "
            "FROM evaluations ORDER BY timestamp ASC"
        ).fetchall()
        reg_rows = sconn.execute(
            "SELECT candidate_id, trace_id, created_at, agent_id, agent_version, "
            "cumulative_reward, trigger_reason, promoted_to_suite, payload_json "
            "FROM regression_queue ORDER BY created_at ASC"
        ).fetchall()
        cal_rows = sconn.execute(
            "SELECT audit_id, trace_id, eval_id, sampled_at, agent_version, status, payload_json "
            "FROM calibration_queue ORDER BY sampled_at ASC"
        ).fetchall()
        cal_rev_rows = sconn.execute(
            "SELECT review_id, audit_id, reviewer_id, reviewed_at, payload_json "
            "FROM calibration_reviews ORDER BY reviewed_at ASC"
        ).fetchall()
        app_rows = sconn.execute(
            "SELECT approval_id, trace_id, agent_id, agent_version, requester_id, tool_name, "
            "idempotency_key, status, created_at, decided_at, decided_by, executed_at, payload_json "
            "FROM approvals ORDER BY created_at ASC"
        ).fetchall()
        aa_rows = sconn.execute(
            "SELECT calibration_key, agent_id, evaluator_digest, judge_model, noise_floor, "
            "created_at, payload_json FROM aa_calibrations ORDER BY created_at ASC"
        ).fetchall()
        audit_rows = sconn.execute(
            "SELECT seq, timestamp, event_type, payload_json, payload_digest, prev_hash, hash "
            "FROM audit_events ORDER BY seq ASC"
        ).fetchall()

    async with target._connection() as tconn:
        for r in trace_rows:
            p_obj = json.loads(r["payload_json"])
            u_id = str((p_obj.get("user_context") or {}).get("user_id", "anonymous"))
            assurance = str(p_obj.get("assurance_level", "full"))
            await tconn.execute(
                """
                INSERT INTO trace_revisions (
                    tenant_id, trace_id, revision, timestamp, agent_id, agent_version,
                    environment, user_id, task_id, latency_ms, cost_usd,
                    fallback_triggered, hitl_escalated, assurance_level, payload_json
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb
                )
                ON CONFLICT (tenant_id, trace_id, revision) DO NOTHING
                """,
                (
                    tenant,
                    r["trace_id"],
                    int(r["revision"]),
                    r["timestamp"],
                    r["agent_id"],
                    r["agent_version"],
                    r["environment"],
                    u_id,
                    r["task_id"],
                    float(r["latency_ms"]),
                    float(r["cost_usd"]),
                    bool(r["fallback_triggered"]),
                    bool(r["hitl_escalated"]),
                    assurance,
                    r["payload_json"],
                ),
            )
            traces_n += 1

        for r in eval_rows:
            p_obj = json.loads(r["payload_json"])
            assurance = str(p_obj.get("assurance_level", "full"))
            await tconn.execute(
                """
                INSERT INTO evaluations (
                    tenant_id, eval_id, trace_id, timestamp, agent_id, agent_version,
                    stage, cumulative_reward, passed_all_blocking, assurance_level, payload_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (tenant_id, eval_id) DO NOTHING
                """,
                (
                    tenant,
                    r["eval_id"],
                    r["trace_id"],
                    r["timestamp"],
                    r["agent_id"],
                    r["agent_version"],
                    r["stage"],
                    float(r["cumulative_reward"]),
                    bool(r["passed_all_blocking"]),
                    assurance,
                    r["payload_json"],
                ),
            )
            evals_n += 1

        for r in reg_rows:
            p_obj = json.loads(r["payload_json"])
            review_status = str(p_obj.get("review_status", "pending_review"))
            await tconn.execute(
                """
                INSERT INTO regression_queue (
                    tenant_id, candidate_id, trace_id, created_at, agent_id, agent_version,
                    cumulative_reward, trigger_reason, review_status, promoted_to_suite, payload_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (tenant_id, candidate_id) DO NOTHING
                """,
                (
                    tenant,
                    r["candidate_id"],
                    r["trace_id"],
                    r["created_at"],
                    r["agent_id"],
                    r["agent_version"],
                    float(r["cumulative_reward"]),
                    r["trigger_reason"],
                    review_status,
                    bool(r["promoted_to_suite"]),
                    r["payload_json"],
                ),
            )
            regs_n += 1

        for r in cal_rows:
            await tconn.execute(
                """
                INSERT INTO calibration_queue (
                    tenant_id, audit_id, trace_id, eval_id, sampled_at,
                    agent_version, status, payload_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (tenant_id, audit_id) DO NOTHING
                """,
                (
                    tenant,
                    r["audit_id"],
                    r["trace_id"],
                    r["eval_id"],
                    r["sampled_at"],
                    r["agent_version"],
                    r["status"],
                    r["payload_json"],
                ),
            )
            cals_n += 1

        for r in cal_rev_rows:
            await tconn.execute(
                """
                INSERT INTO calibration_reviews (
                    tenant_id, review_id, audit_id, reviewer_id, reviewed_at, payload_json
                ) VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (tenant_id, review_id) DO NOTHING
                """,
                (
                    tenant,
                    r["review_id"],
                    r["audit_id"],
                    r["reviewer_id"],
                    r["reviewed_at"],
                    r["payload_json"],
                ),
            )
            cal_revs_n += 1

        for r in app_rows:
            await tconn.execute(
                """
                INSERT INTO approvals (
                    tenant_id, approval_id, trace_id, agent_id, agent_version, requester_id,
                    tool_name, idempotency_key, status, created_at, decided_at, decided_by,
                    executed_at, payload_json
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb
                )
                ON CONFLICT (tenant_id, approval_id) DO NOTHING
                """,
                (
                    tenant,
                    r["approval_id"],
                    r["trace_id"],
                    r["agent_id"],
                    r["agent_version"],
                    r["requester_id"],
                    r["tool_name"],
                    r["idempotency_key"],
                    r["status"],
                    r["created_at"],
                    r["decided_at"],
                    r["decided_by"],
                    r["executed_at"],
                    r["payload_json"],
                ),
            )
            approvals_n += 1

        for r in aa_rows:
            await tconn.execute(
                """
                INSERT INTO aa_calibrations (
                    tenant_id, calibration_key, agent_id, evaluator_digest,
                    judge_model, noise_floor, created_at, payload_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (tenant_id, calibration_key) DO NOTHING
                """,
                (
                    tenant,
                    r["calibration_key"],
                    r["agent_id"],
                    r["evaluator_digest"],
                    r["judge_model"],
                    float(r["noise_floor"]),
                    r["created_at"],
                    r["payload_json"],
                ),
            )
            aa_n += 1

        await tconn.commit()

    # Copy audit_events verbatim preserving exact hash chain
    for r in audit_rows:
        p_json = str(r["payload_json"])
        p_digest = str(r["payload_digest"]) if r["payload_digest"] else ""
        if not p_digest:
            # Legacy Wave 3 row without payload_digest column populated:
            # preserve empty digest so averify_audit_chain uses legacy hash formula
            p_digest = ""
        else:
            # Ensure digest matches canonical json
            p_digest = str(r["payload_digest"]) or compute_payload_digest(p_json)
        await target.ainsert_migrated_audit_event(
            seq=int(r["seq"]),
            timestamp=str(r["timestamp"]),
            event_type=str(r["event_type"]),
            canonical_payload_json=p_json,
            payload_digest=p_digest,
            prev_hash=str(r["prev_hash"]),
            event_hash=str(r["hash"]),
        )
        audit_n += 1

    tgt_chain = await target.averify_audit_chain()

    return MigrationReport(
        tenant_id=tenant,
        trace_revisions_migrated=traces_n,
        evaluations_migrated=evals_n,
        regressions_migrated=regs_n,
        calibrations_migrated=cals_n,
        calibration_reviews_migrated=cal_revs_n,
        approvals_migrated=approvals_n,
        aa_calibrations_migrated=aa_n,
        audit_events_migrated=audit_n,
        target_chain_valid=src_chain.valid and tgt_chain.valid,
    )


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, default=str))


def main(argv: list[str] | None = None) -> None:
    """Entry point for `eval-store` CLI."""
    parser = argparse.ArgumentParser(
        prog="eval-store",
        description="Enterprise Agent Eval Platform — TraceStore migration, retention & erasure CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # eval-store migrate sqlite->postgres
    p_mig = sub.add_parser(
        "migrate",
        help="Migrate a SQLite TraceStore to PostgresTraceStore preserving audit chain integrity.",
    )
    p_mig.add_argument(
        "direction",
        nargs="?",
        default="sqlite->postgres",
        help="Migration direction (default: sqlite->postgres).",
    )
    p_mig.add_argument(
        "--from-sqlite",
        default=os.getenv("EVAL_STORE_DIR", ".eval_store"),
        help="Path to source SQLite store directory (default: .eval_store).",
    )
    p_mig.add_argument(
        "--to-postgres",
        default=os.getenv("EVAL_POSTGRES_DSN", ""),
        help="Target PostgreSQL DSN (defaults to EVAL_POSTGRES_DSN).",
    )
    p_mig.add_argument(
        "--tenant-id",
        default=os.getenv("EVAL_TENANT_ID", "default"),
        help="Target tenant_id (default: default).",
    )

    # eval-store retention
    p_ret = sub.add_parser(
        "retention",
        help="Apply per-environment retention policy (purges expired operational rows; preserves audit chain).",
    )
    p_ret.add_argument("--store-dir", default=None, help="SQLite store directory (if using sqlite).")
    p_ret.add_argument("--production-days", type=int, default=90)
    p_ret.add_argument("--offline-eval-days", type=int, default=30)
    p_ret.add_argument("--staging-days", type=int, default=14)

    # eval-store erase-user
    p_era = sub.add_parser(
        "erase-user",
        help="Per-user GDPR erasure of operational rows while keeping the audit hash chain intact.",
    )
    p_era.add_argument("--store-dir", default=None)
    p_era.add_argument("--user-id", required=True)
    p_era.add_argument("--actor", required=True)
    p_era.add_argument("--reason", default="GDPR erasure request")

    # eval-store verify-chain
    p_ver = sub.add_parser(
        "verify-chain",
        help="Verify cryptographic SHA-256 hash chain integrity of the active TraceStore.",
    )
    p_ver.add_argument("--store-dir", default=None)

    args = parser.parse_args(argv)

    if args.command == "migrate":
        norm_dir = str(args.direction).lower().replace("→", "->").replace("_to_", "->").replace("-to-", "->")
        if norm_dir != "sqlite->postgres":
            parser.error(f"Unsupported migration direction '{args.direction}'. Use 'sqlite->postgres'.")
        if not args.to_postgres:
            parser.error("Target Postgres DSN required via --to-postgres or EVAL_POSTGRES_DSN.")
        source = SQLiteTraceStore(Path(args.from_sqlite))
        target = PostgresTraceStore(dsn=args.to_postgres, tenant_id=args.tenant_id)
        report = asyncio.run(migrate_sqlite_to_postgres(source, target))
        _print_json(report.model_dump(mode="json"))
        sys.exit(0 if report.target_chain_valid else 1)

    if args.command == "retention":
        store = build_trace_store_from_env(args.store_dir)
        policy = RetentionPolicy(
            production_days=args.production_days,
            offline_eval_days=args.offline_eval_days,
            staging_days=args.staging_days,
        )
        rep = asyncio.run(store.aapply_retention_policy(policy))
        _print_json(rep.model_dump(mode="json"))
        sys.exit(0)

    if args.command == "erase-user":
        store = build_trace_store_from_env(args.store_dir)
        rep = asyncio.run(
            store.aerase_user_data(args.user_id, actor_id=args.actor, reason=args.reason)
        )
        _print_json(rep.model_dump(mode="json"))
        sys.exit(0 if rep.audit_chain_intact else 1)

    if args.command == "verify-chain":
        store = build_trace_store_from_env(args.store_dir)
        ver = asyncio.run(store.averify_audit_chain())
        _print_json(ver.model_dump(mode="json"))
        sys.exit(0 if ver.valid else 1)


if __name__ == "__main__":
    main()
