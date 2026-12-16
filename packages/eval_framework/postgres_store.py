"""Async psycopg3 PostgresTraceStore with tenant_id, JSONB, hash-chained audit & GDPR erasure.

Implements Phase 4 Wave B — Items B1 & B2:
- Built on `psycopg` v3 async (`AsyncConnection` / `AsyncConnectionPool`), configured purely
  via `EVAL_POSTGRES_DSN` & `EVAL_TENANT_ID` (zero-infra SQLite stays the default).
- Full payload stored as JSONB alongside indexed typed columns (`tenant_id`, `agent_id`,
  `agent_version`, `timestamp`, `cumulative_reward`, `fallback_triggered`, `hitl_escalated`,
  `assurance_level`, `user_id`).
- Append-only `audit_events` table carrying `payload_digest` + Wave 3.5 SHA-256 hash chain,
  so per-user GDPR erasure never breaks chain verification.
- Optional `pgvector` extension stays OFF by default (`EVAL_ENABLE_PGVECTOR=false`).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import random
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from eval_framework.calibration import should_sample_stratified
from eval_framework.pii_redactor import PIIRedactor
from eval_framework.schemas import (
    AACalibrationRecord,
    ApprovalMetrics,
    AuditChainVerification,
    CalibrationAuditItem,
    CalibrationReviewEntry,
    DashboardCounts,
    ErasureReport,
    EvaluationRecord,
    ExecutionBundle,
    HITLApprovalRecord,
    RegressionCandidate,
    RetentionPolicy,
    RetentionReport,
    TracePageItem,
    TracePageResponse,
    utc_now_iso,
)
from eval_framework.trace_store import (
    ALLOWED_TERNARY_SCORES,
    GENESIS_HASH,
    TraceStore,
    compute_audit_hash,
    compute_payload_digest,
    decode_trace_cursor,
    encode_trace_cursor,
    sanitize_audit_payload,
)


def _append_jsonl_line(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _decode_json_field(val: Any) -> str:
    if isinstance(val, (dict, list)):
        return json.dumps(val, default=str)
    return str(val)


def _normalize_ts(val: Any) -> str:
    """Preserve exact ISO-8601 UTC formatting when psycopg3 returns datetime for TIMESTAMPTZ."""
    if isinstance(val, datetime):
        dt = val.replace(tzinfo=timezone.utc) if val.tzinfo is None else val.astimezone(timezone.utc)
        return dt.isoformat()
    return str(val)


def _run_sync(coro: Any) -> Any:
    """Bridge async Postgres calls when invoked through legacy sync TraceStore methods."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    raise RuntimeError(
        "PostgresTraceStore sync method called inside a running event loop; "
        "use the async `a*` TraceStore methods instead."
    )


class PostgresTraceStore(TraceStore):
    """Multi-tenant async psycopg3 PostgreSQL implementation of TraceStore."""

    def __init__(
        self,
        dsn: str | None = None,
        *,
        tenant_id: str | None = None,
        conn_factory: Callable[[], Any] | None = None,
        redactor: PIIRedactor | None = None,
        rng: random.Random | None = None,
        enable_pgvector: bool = False,
    ) -> None:
        self.dsn = dsn or os.getenv("EVAL_POSTGRES_DSN", "")
        self.tenant_id = (tenant_id or os.getenv("EVAL_TENANT_ID") or "default").strip()
        self._conn_factory = conn_factory
        self.redactor = redactor or PIIRedactor()
        self._rng = rng or random.Random()
        self.enable_pgvector = enable_pgvector
        self._audit_async_lock = asyncio.Lock()

    async def aensure_schema(self) -> None:
        """Verify pgvector availability if enabled and confirm database connectivity."""
        async with self._connection() as conn:
            if self.enable_pgvector:
                try:
                    cur = await conn.execute(
                        "SELECT 1 FROM pg_extension WHERE extname = 'vector'"
                    )
                    if await cur.fetchone() is None:
                        raise RuntimeError("pgvector extension is not installed.")
                except Exception as exc:
                    raise RuntimeError(f"pgvector requested but unavailable: {exc}") from exc

    @asynccontextmanager
    async def _connection(self) -> AsyncIterator[Any]:
        if self._conn_factory is not None:
            cm = self._conn_factory()
            async with cm as conn:
                yield conn
            return

        if not self.dsn:
            raise ValueError(
                "EVAL_POSTGRES_DSN (or explicit dsn) is required for PostgresTraceStore."
            )
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise ImportError(
                "psycopg3 is not installed. Install with: pip install 'eval-framework[postgres]'"
            ) from exc

        async with await psycopg.AsyncConnection.connect(
            self.dsn, row_factory=dict_row
        ) as conn:
            await conn.execute(
                "SELECT set_config('app.current_tenant_id', %s, false)",
                (self.tenant_id,),
            )
            yield conn

    # ------------------------------------------------------------------
    # Audit Hash Chain (append-only, digest-based)
    # ------------------------------------------------------------------

    async def alog_audit_event(self, event_type: str, payload: dict[str, Any]) -> None:
        ts = utc_now_iso()
        clean_payload = sanitize_audit_payload(payload)
        canonical_payload = json.dumps(
            clean_payload, sort_keys=True, separators=(",", ":"), default=str
        )
        p_digest = compute_payload_digest(canonical_payload)

        async with self._audit_async_lock, self._connection() as conn:
            cur = await conn.execute(
                "SELECT seq, hash FROM audit_events WHERE tenant_id = %s ORDER BY seq DESC LIMIT 1",
                (self.tenant_id,),
            )
            last = await cur.fetchone()
            next_seq = (int(last["seq"]) + 1) if last is not None else 1
            prev_hash = str(last["hash"]) if last is not None else GENESIS_HASH
            ev_hash = compute_audit_hash(
                seq=next_seq,
                timestamp=ts,
                event_type=event_type,
                canonical_payload_json=canonical_payload,
                prev_hash=prev_hash,
                payload_digest=p_digest,
            )
            await conn.execute(
                """
                INSERT INTO audit_events (
                    tenant_id, seq, timestamp, event_type, payload_json,
                    payload_digest, prev_hash, hash
                ) VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s)
                """,
                (
                    self.tenant_id,
                    next_seq,
                    ts,
                    event_type,
                    canonical_payload,
                    p_digest,
                    prev_hash,
                    ev_hash,
                ),
            )
            await conn.commit()

    async def ainsert_migrated_audit_event(
        self,
        *,
        seq: int,
        timestamp: str,
        event_type: str,
        canonical_payload_json: str,
        payload_digest: str,
        prev_hash: str,
        event_hash: str,
    ) -> None:
        """Insert a verbatim hash-chained audit event during SQLite -> Postgres migration."""
        async with self._connection() as conn:
            await conn.execute(
                """
                INSERT INTO audit_events (
                    tenant_id, seq, timestamp, event_type, payload_json,
                    payload_digest, prev_hash, hash
                ) VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s)
                ON CONFLICT (tenant_id, seq) DO NOTHING
                """,
                (
                    self.tenant_id,
                    seq,
                    timestamp,
                    event_type,
                    canonical_payload_json,
                    payload_digest,
                    prev_hash,
                    event_hash,
                ),
            )
            await conn.commit()

    async def averify_audit_chain(self) -> AuditChainVerification:
        errors: list[str] = []
        first_invalid: int | None = None

        async with self._connection() as conn:
            cur = await conn.execute(
                "SELECT seq, timestamp, event_type, payload_json, payload_digest, prev_hash, hash "
                "FROM audit_events WHERE tenant_id = %s ORDER BY seq ASC",
                (self.tenant_id,),
            )
            rows = await cur.fetchall()

        expected_prev = GENESIS_HASH
        expected_seq = 1
        for row in rows:
            seq = int(row["seq"])
            ts = _normalize_ts(row["timestamp"])
            ev_type = str(row["event_type"])
            raw_payload = row["payload_json"]
            if isinstance(raw_payload, str):
                payload_obj = json.loads(raw_payload)
            else:
                payload_obj = raw_payload
            canonical_payload = json.dumps(
                payload_obj, sort_keys=True, separators=(",", ":"), default=str
            )
            p_digest = str(row["payload_digest"] or "")
            prev_hash = str(row["prev_hash"])
            stored_hash = str(row["hash"])

            if seq != expected_seq:
                errors.append(f"Postgres seq mismatch: expected {expected_seq}, got {seq}.")
                if first_invalid is None:
                    first_invalid = expected_seq
            if prev_hash != expected_prev:
                errors.append(f"Postgres seq={seq} prev_hash mismatch.")
                if first_invalid is None:
                    first_invalid = seq
            if p_digest and compute_payload_digest(canonical_payload) != p_digest:
                errors.append(f"Postgres seq={seq} payload_digest mismatch.")
                if first_invalid is None:
                    first_invalid = seq

            recomputed = compute_audit_hash(
                seq=seq,
                timestamp=ts,
                event_type=ev_type,
                canonical_payload_json=canonical_payload,
                prev_hash=prev_hash,
                payload_digest=p_digest or None,
            )
            if stored_hash != recomputed:
                errors.append(f"Postgres seq={seq} hash mismatch.")
                if first_invalid is None:
                    first_invalid = seq

            expected_prev = stored_hash
            expected_seq = seq + 1

        return AuditChainVerification(
            valid=len(errors) == 0,
            db_events=len(rows),
            jsonl_events=len(rows),
            first_invalid_seq=first_invalid,
            errors=errors,
        )

    async def alist_audit_events(self, *, limit: int = 50) -> list[dict[str, Any]]:
        async with self._connection() as conn:
            cur = await conn.execute(
                "SELECT seq, timestamp, event_type, payload_json, payload_digest, prev_hash, hash "
                "FROM audit_events WHERE tenant_id = %s ORDER BY seq DESC LIMIT %s",
                (self.tenant_id, limit),
            )
            rows = await cur.fetchall()
        events = []
        for r in rows:
            raw_p = r["payload_json"]
            payload_obj = json.loads(raw_p) if isinstance(raw_p, str) else raw_p
            events.append(
                {
                    "seq": int(r["seq"]),
                    "timestamp": _normalize_ts(r["timestamp"]),
                    "event_type": str(r["event_type"]),
                    "payload": payload_obj,
                    "payload_digest": str(r["payload_digest"]),
                    "prev_hash": str(r["prev_hash"]),
                    "hash": str(r["hash"]),
                }
            )
        return events

    # ------------------------------------------------------------------
    # Traces (Append-only revisions)
    # ------------------------------------------------------------------

    async def asave_trace(
        self, bundle: ExecutionBundle, *, redact_pii: bool | None = None
    ) -> str:
        should_redact = (bundle.environment == "production") if redact_pii is None else redact_pii
        redaction_counts: dict[str, int] = {}
        to_store = bundle
        if should_redact:
            to_store, redaction_counts = self.redactor.redact_bundle(bundle)

        async with self._connection() as conn:
            cur = await conn.execute(
                "SELECT COALESCE(MAX(revision), 0) AS max_rev FROM trace_revisions "
                "WHERE tenant_id = %s AND trace_id = %s",
                (self.tenant_id, to_store.trace_id),
            )
            row = await cur.fetchone()
            next_rev = int(row["max_rev"]) + 1 if row is not None else 1
            await conn.execute(
                """
                INSERT INTO trace_revisions (
                    tenant_id, trace_id, revision, timestamp, agent_id, agent_version,
                    environment, user_id, task_id, latency_ms, cost_usd,
                    fallback_triggered, hitl_escalated, assurance_level, payload_json
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb
                )
                """,
                (
                    self.tenant_id,
                    to_store.trace_id,
                    next_rev,
                    to_store.timestamp,
                    to_store.agent_id,
                    to_store.agent_version,
                    to_store.environment,
                    to_store.user_context.user_id,
                    to_store.task_id,
                    to_store.latency_ms,
                    to_store.cost_usd,
                    bool(to_store.fallback_triggered),
                    bool(to_store.hitl_escalated),
                    to_store.assurance_level,
                    to_store.model_dump_json(),
                ),
            )
            await conn.commit()

        await self.alog_audit_event(
            "trace_saved",
            {
                "trace_id": to_store.trace_id,
                "revision": next_rev,
                "agent_id": to_store.agent_id,
                "agent_version": to_store.agent_version,
                "environment": to_store.environment,
                "pii_redacted": should_redact,
                "redaction_counts": redaction_counts,
            },
        )
        return to_store.trace_id

    async def aget_trace(self, trace_id: str) -> ExecutionBundle | None:
        async with self._connection() as conn:
            cur = await conn.execute(
                "SELECT payload_json FROM trace_revisions "
                "WHERE tenant_id = %s AND trace_id = %s ORDER BY revision DESC LIMIT 1",
                (self.tenant_id, trace_id),
            )
            row = await cur.fetchone()
        if row is None:
            return None
        return ExecutionBundle.model_validate_json(_decode_json_field(row["payload_json"]))

    async def aget_trace_revisions(self, trace_id: str) -> list[ExecutionBundle]:
        async with self._connection() as conn:
            cur = await conn.execute(
                "SELECT payload_json FROM trace_revisions "
                "WHERE tenant_id = %s AND trace_id = %s ORDER BY revision ASC",
                (self.tenant_id, trace_id),
            )
            rows = await cur.fetchall()
        return [
            ExecutionBundle.model_validate_json(_decode_json_field(r["payload_json"]))
            for r in rows
        ]

    async def alist_traces(
        self, *, agent_version: str | None = None, limit: int = 100
    ) -> list[ExecutionBundle]:
        async with self._connection() as conn:
            if agent_version:
                cur = await conn.execute(
                    """
                    SELECT tr.payload_json
                    FROM trace_revisions tr
                    INNER JOIN (
                        SELECT tenant_id, trace_id, MAX(revision) AS max_rev
                        FROM trace_revisions
                        WHERE tenant_id = %s
                        GROUP BY tenant_id, trace_id
                    ) latest ON tr.tenant_id = latest.tenant_id
                        AND tr.trace_id = latest.trace_id
                        AND tr.revision = latest.max_rev
                    WHERE tr.tenant_id = %s AND tr.agent_version = %s
                    ORDER BY tr.timestamp DESC LIMIT %s
                    """,
                    (self.tenant_id, self.tenant_id, agent_version, limit),
                )
            else:
                cur = await conn.execute(
                    """
                    SELECT tr.payload_json
                    FROM trace_revisions tr
                    INNER JOIN (
                        SELECT tenant_id, trace_id, MAX(revision) AS max_rev
                        FROM trace_revisions
                        WHERE tenant_id = %s
                        GROUP BY tenant_id, trace_id
                    ) latest ON tr.tenant_id = latest.tenant_id
                        AND tr.trace_id = latest.trace_id
                        AND tr.revision = latest.max_rev
                    WHERE tr.tenant_id = %s
                    ORDER BY tr.timestamp DESC LIMIT %s
                    """,
                    (self.tenant_id, self.tenant_id, limit),
                )
            rows = await cur.fetchall()
        return [
            ExecutionBundle.model_validate_json(_decode_json_field(r["payload_json"]))
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Evaluations & Calibration
    # ------------------------------------------------------------------

    def _redact_evaluation_record(self, record: EvaluationRecord) -> EvaluationRecord:
        redacted_results = []
        for res in record.results:
            clean_exp, _ = self.redactor.redact_text(res.explanation)
            redacted_results.append(res.model_copy(update={"explanation": clean_exp}))
        return record.model_copy(update={"results": redacted_results})

    async def asave_evaluation(
        self,
        record: EvaluationRecord,
        *,
        bundle: ExecutionBundle | None = None,
        calibration_sample_rate: float = 0.0,
    ) -> str:
        clean_record = self._redact_evaluation_record(record)
        async with self._connection() as conn:
            if clean_record.idempotency_key:
                cur = await conn.execute(
                    "SELECT eval_id FROM evaluations "
                    "WHERE tenant_id = %s AND idempotency_key = %s",
                    (self.tenant_id, clean_record.idempotency_key),
                )
                existing = await cur.fetchone()
                if existing is not None:
                    return str(existing["eval_id"])
            if clean_record.idempotency_key:
                await conn.execute(
                    """
                    INSERT INTO evaluations (
                        tenant_id, eval_id, trace_id, timestamp, agent_id, agent_version,
                        stage, cumulative_reward, passed_all_blocking, assurance_level,
                        idempotency_key, payload_json
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                    ON CONFLICT (tenant_id, eval_id) DO UPDATE SET
                        cumulative_reward = EXCLUDED.cumulative_reward,
                        passed_all_blocking = EXCLUDED.passed_all_blocking,
                        assurance_level = EXCLUDED.assurance_level,
                        payload_json = EXCLUDED.payload_json
                    """,
                    (
                        self.tenant_id,
                        clean_record.eval_id,
                        clean_record.trace_id,
                        clean_record.timestamp,
                        clean_record.agent_id,
                        clean_record.agent_version,
                        clean_record.stage,
                        clean_record.cumulative_reward,
                        bool(clean_record.passed_all_blocking),
                        clean_record.assurance_level,
                        clean_record.idempotency_key,
                        clean_record.model_dump_json(),
                    ),
                )
            else:
                await conn.execute(
                    """
                    INSERT INTO evaluations (
                        tenant_id, eval_id, trace_id, timestamp, agent_id, agent_version,
                        stage, cumulative_reward, passed_all_blocking, assurance_level, payload_json
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                    ON CONFLICT (tenant_id, eval_id) DO UPDATE SET
                        cumulative_reward = EXCLUDED.cumulative_reward,
                        passed_all_blocking = EXCLUDED.passed_all_blocking,
                        assurance_level = EXCLUDED.assurance_level,
                        payload_json = EXCLUDED.payload_json
                    """,
                    (
                        self.tenant_id,
                        clean_record.eval_id,
                        clean_record.trace_id,
                        clean_record.timestamp,
                        clean_record.agent_id,
                        clean_record.agent_version,
                        clean_record.stage,
                        clean_record.cumulative_reward,
                        bool(clean_record.passed_all_blocking),
                        clean_record.assurance_level,
                        clean_record.model_dump_json(),
                    ),
                )
            await conn.commit()

        await self.alog_audit_event(
            "evaluation_saved",
            {
                "eval_id": clean_record.eval_id,
                "trace_id": clean_record.trace_id,
                "stage": clean_record.stage,
                "cumulative_reward": clean_record.cumulative_reward,
                "bundle_digest": clean_record.bundle_digest,
                "evaluator_digest": clean_record.evaluator_digest,
                "git_sha": clean_record.git_sha,
            },
        )

        if bundle is not None and bundle.environment == "production":
            chosen_stream: Literal["uniform", "stratified"] | None = None
            sampling_reason = ""
            if calibration_sample_rate > 0.0 and self._rng.random() < calibration_sample_rate:
                today_prefix = utc_now_iso()[:10]
                async with self._connection() as conn:
                    cur = await conn.execute(
                        "SELECT COUNT(*) AS cnt FROM calibration_queue "
                        "WHERE tenant_id = %s AND CAST(sampled_at AS TEXT) LIKE %s",
                        (self.tenant_id, f"{today_prefix}%"),
                    )
                    cnt_row = await cur.fetchone()
                if int(cnt_row["cnt"]) < 100:
                    chosen_stream = "uniform"
                    sampling_reason = "uniform_random"

            if chosen_stream is None:
                is_strat, strat_reason = should_sample_stratified(clean_record)
                if is_strat and calibration_sample_rate > 0.0:
                    chosen_stream = "stratified"
                    sampling_reason = strat_reason

            if chosen_stream is not None:
                redacted_bundle, _ = self.redactor.redact_bundle(bundle)
                item = CalibrationAuditItem(
                    trace_id=clean_record.trace_id,
                    eval_id=clean_record.eval_id,
                    agent_id=clean_record.agent_id,
                    agent_version=clean_record.agent_version,
                    task_input=redacted_bundle.task_input,
                    output=redacted_bundle.output,
                    verifier_results=clean_record.results,
                    sampling_stream=chosen_stream,
                    sampling_reason=sampling_reason,
                )
                async with self._connection() as conn:
                    await conn.execute(
                        """
                        INSERT INTO calibration_queue (
                            tenant_id, audit_id, trace_id, eval_id, sampled_at,
                            agent_version, status, payload_json
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                        ON CONFLICT (tenant_id, audit_id) DO NOTHING
                        """,
                        (
                            self.tenant_id,
                            item.audit_id,
                            item.trace_id,
                            item.eval_id,
                            item.sampled_at,
                            item.agent_version,
                            item.status,
                            item.model_dump_json(),
                        ),
                    )
                    await conn.commit()
                await self.alog_audit_event(
                    "calibration_sampled",
                    {
                        "audit_id": item.audit_id,
                        "trace_id": clean_record.trace_id,
                        "sampling_stream": chosen_stream,
                        "sampling_reason": sampling_reason,
                    },
                )
        return clean_record.eval_id

    async def aget_evaluations(self, trace_id: str) -> list[EvaluationRecord]:
        async with self._connection() as conn:
            cur = await conn.execute(
                "SELECT payload_json FROM evaluations "
                "WHERE tenant_id = %s AND trace_id = %s ORDER BY timestamp ASC",
                (self.tenant_id, trace_id),
            )
            rows = await cur.fetchall()
        return [
            EvaluationRecord.model_validate_json(_decode_json_field(r["payload_json"]))
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Regressions
    # ------------------------------------------------------------------

    async def aenqueue_regression_candidate(self, candidate: RegressionCandidate) -> str:
        redacted, counts = self.redactor.redact_candidate(candidate)
        async with self._connection() as conn:
            await conn.execute(
                """
                INSERT INTO regression_queue (
                    tenant_id, candidate_id, trace_id, created_at, agent_id, agent_version,
                    cumulative_reward, trigger_reason, review_status, promoted_to_suite, payload_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (tenant_id, candidate_id) DO UPDATE SET
                    review_status = EXCLUDED.review_status,
                    promoted_to_suite = EXCLUDED.promoted_to_suite,
                    payload_json = EXCLUDED.payload_json
                """,
                (
                    self.tenant_id,
                    redacted.candidate_id,
                    redacted.trace_id,
                    redacted.created_at,
                    redacted.agent_id,
                    redacted.agent_version,
                    redacted.cumulative_reward,
                    redacted.trigger_reason,
                    redacted.review_status,
                    bool(redacted.promoted_to_suite),
                    redacted.model_dump_json(),
                ),
            )
            await conn.commit()
        await self.alog_audit_event(
            "regression_candidate_captured",
            {
                "candidate_id": redacted.candidate_id,
                "trace_id": redacted.trace_id,
                "cumulative_reward": redacted.cumulative_reward,
                "redaction_counts": counts,
            },
        )
        return redacted.candidate_id

    async def alist_regression_candidates(
        self, *, include_promoted: bool = False
    ) -> list[RegressionCandidate]:
        async with self._connection() as conn:
            if include_promoted:
                cur = await conn.execute(
                    "SELECT payload_json FROM regression_queue "
                    "WHERE tenant_id = %s ORDER BY created_at DESC",
                    (self.tenant_id,),
                )
            else:
                cur = await conn.execute(
                    "SELECT payload_json FROM regression_queue "
                    "WHERE tenant_id = %s AND promoted_to_suite = %s ORDER BY created_at DESC",
                    (self.tenant_id, False),
                )
            rows = await cur.fetchall()
        return [
            RegressionCandidate.model_validate_json(_decode_json_field(r["payload_json"]))
            for r in rows
        ]

    async def areview_regression_candidate(
        self,
        candidate_id: str,
        *,
        reviewer_id: str,
        decision: Literal["approved", "rejected"],
        notes: str = "",
    ) -> RegressionCandidate:
        async with self._connection() as conn:
            cur = await conn.execute(
                "SELECT payload_json FROM regression_queue WHERE tenant_id = %s AND candidate_id = %s",
                (self.tenant_id, candidate_id),
            )
            row = await cur.fetchone()
            if row is None:
                raise KeyError(f"Regression candidate not found: {candidate_id}")
            cand = RegressionCandidate.model_validate_json(_decode_json_field(row["payload_json"]))
            updated = cand.model_copy(
                update={
                    "review_status": decision,
                    "reviewed_by": reviewer_id,
                    "reviewed_at": utc_now_iso(),
                    "review_notes": notes,
                }
            )
            await conn.execute(
                "UPDATE regression_queue SET review_status = %s, payload_json = %s::jsonb "
                "WHERE tenant_id = %s AND candidate_id = %s",
                (decision, updated.model_dump_json(), self.tenant_id, candidate_id),
            )
            await conn.commit()
        await self.alog_audit_event(
            "regression_candidate_reviewed",
            {"candidate_id": candidate_id, "reviewer_id": reviewer_id, "decision": decision},
        )
        return updated

    async def apromote_regression_candidate_to_jsonl(
        self,
        candidate_id: str,
        target_jsonl: Path | str,
        *,
        actor_id: str = "system",
    ) -> RegressionCandidate:
        async with self._connection() as conn:
            cur = await conn.execute(
                "SELECT payload_json FROM regression_queue WHERE tenant_id = %s AND candidate_id = %s",
                (self.tenant_id, candidate_id),
            )
            row = await cur.fetchone()
            if row is None:
                raise KeyError(f"Regression candidate not found: {candidate_id}")
            cand = RegressionCandidate.model_validate_json(_decode_json_field(row["payload_json"]))
            if cand.review_status != "approved":
                raise PermissionError(
                    f"Regression candidate '{candidate_id}' has review_status='{cand.review_status}'. "
                    "Promotion requires explicit human review approval first."
                )
            updated = cand.model_copy(update={"promoted_to_suite": True})
            await conn.execute(
                "UPDATE regression_queue SET promoted_to_suite = %s, payload_json = %s::jsonb "
                "WHERE tenant_id = %s AND candidate_id = %s",
                (True, updated.model_dump_json(), self.tenant_id, candidate_id),
            )
            await conn.commit()

        out_path = Path(target_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "id": f"reg_{updated.candidate_id[:8]}",
            "trace_id": updated.trace_id,
            "query": updated.task_input,
            "category": updated.failure_tags[0] if updated.failure_tags else "regression",
            "access_level": updated.user_context.roles[0]
            if updated.user_context.roles
            else "internal",
            "failure_tags": updated.failure_tags,
            "trigger_reason": updated.trigger_reason,
            "captured_reward": updated.cumulative_reward,
            "reviewed_by": updated.reviewed_by,
        }
        await asyncio.to_thread(_append_jsonl_line, out_path, json.dumps(entry))

        await self.alog_audit_event(
            "regression_candidate_promoted",
            {"candidate_id": candidate_id, "target_jsonl": str(out_path), "actor_id": actor_id},
        )
        return updated

    # ------------------------------------------------------------------
    # Calibration & HITL Approvals & A/A Calibration
    # ------------------------------------------------------------------

    async def alist_calibration_items(
        self, *, status: str | None = None
    ) -> list[CalibrationAuditItem]:
        async with self._connection() as conn:
            if status:
                cur = await conn.execute(
                    "SELECT payload_json FROM calibration_queue "
                    "WHERE tenant_id = %s AND status = %s ORDER BY sampled_at DESC",
                    (self.tenant_id, status),
                )
            else:
                cur = await conn.execute(
                    "SELECT payload_json FROM calibration_queue "
                    "WHERE tenant_id = %s ORDER BY sampled_at DESC",
                    (self.tenant_id,),
                )
            rows = await cur.fetchall()
        return [
            CalibrationAuditItem.model_validate_json(_decode_json_field(r["payload_json"]))
            for r in rows
        ]

    async def arecord_human_calibration(
        self,
        audit_id: str,
        human_scores: dict[str, float],
        reviewer_notes: str = "",
        *,
        actor_id: str = "system",
    ) -> CalibrationAuditItem:
        if not human_scores:
            raise ValueError("human_scores must include at least one verifier score.")

        async with self._connection() as conn:
            cur = await conn.execute(
                "SELECT payload_json FROM calibration_queue WHERE tenant_id = %s AND audit_id = %s",
                (self.tenant_id, audit_id),
            )
            row = await cur.fetchone()
            if row is None:
                raise KeyError(f"Calibration audit item not found: {audit_id}")
            item = CalibrationAuditItem.model_validate_json(_decode_json_field(row["payload_json"]))
            valid_vids = {r.verifier_id for r in item.verifier_results}
            validated_scores: dict[str, float] = {}
            for vid, raw_val in human_scores.items():
                if valid_vids and vid not in valid_vids:
                    raise ValueError(f"Unknown verifier_id '{vid}' for audit item '{audit_id}'.")
                val = float(raw_val)
                if val not in ALLOWED_TERNARY_SCORES:
                    raise ValueError(
                        f"Invalid ternary score {val} for '{vid}'. Must be one of {{0.0, 0.5, 1.0}}."
                    )
                validated_scores[vid] = val

            clean_notes, _ = self.redactor.redact_text(reviewer_notes)
            review_entry = CalibrationReviewEntry(
                reviewer_id=actor_id,
                human_scores=validated_scores,
                reviewer_notes=clean_notes,
            )
            await conn.execute(
                """
                INSERT INTO calibration_reviews (
                    tenant_id, review_id, audit_id, reviewer_id, reviewed_at, payload_json
                ) VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                """,
                (
                    self.tenant_id,
                    review_entry.review_id,
                    audit_id,
                    actor_id,
                    review_entry.reviewed_at,
                    review_entry.model_dump_json(),
                ),
            )
            all_reviews = [*item.reviews, review_entry]
            agg: dict[str, list[float]] = {}
            for rev in all_reviews:
                for vid, sc in rev.human_scores.items():
                    agg.setdefault(vid, []).append(sc)
            consensus = {vid: round(sum(vals) / len(vals), 4) for vid, vals in agg.items()}
            updated = item.model_copy(
                update={
                    "reviews": all_reviews,
                    "human_scores": consensus,
                    "reviewer_notes": clean_notes,
                    "status": "reviewed",
                }
            )
            await conn.execute(
                "UPDATE calibration_queue SET status = %s, payload_json = %s::jsonb "
                "WHERE tenant_id = %s AND audit_id = %s",
                ("reviewed", updated.model_dump_json(), self.tenant_id, audit_id),
            )
            await conn.commit()

        await self.alog_audit_event(
            "calibration_reviewed",
            {"audit_id": audit_id, "review_id": review_entry.review_id, "actor_id": actor_id},
        )
        try:
            from eval_framework.telemetry import get_telemetry

            tel = get_telemetry()
            ai_by_vid = {r.verifier_id: float(r.score) for r in item.verifier_results}
            for vid, h_val in validated_scores.items():
                if vid in ai_by_vid:
                    tel.record_calibration_drift(
                        agent_version=item.agent_version,
                        verifier_id=vid,
                        abs_diff=abs(float(h_val) - ai_by_vid[vid]),
                    )
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).debug("Calibration drift telemetry skipped: %s", exc)

        # Wave D1: Material disagreements (>= 0.5) become proposed dataset items (pending_review)
        ai_map = {r.verifier_id: float(r.score) for r in item.verifier_results if not r.skipped}
        disagreed = [
            f"{vid}(ai={ai_map[vid]:.2f},human={h_val:.2f})"
            for vid, h_val in validated_scores.items()
            if vid in ai_map and abs(float(h_val) - ai_map[vid]) >= 0.5
        ]
        if disagreed:
            await self.aenqueue_regression_candidate(
                RegressionCandidate(
                    trace_id=item.trace_id,
                    agent_id=item.agent_id,
                    agent_version=item.agent_version,
                    task_input=item.task_input,
                    output=item.output,
                    cumulative_reward=round(
                        sum(validated_scores.values()) / max(1, len(validated_scores)), 4
                    ),
                    failure_tags=["calibration_disagreement", *[d.split("(")[0] for d in disagreed]],
                    trigger_reason=f"calibration_disagreement:{';'.join(disagreed)}",
                    review_status="pending_review",
                )
            )
        return updated

    async def acreate_approval(self, record: HITLApprovalRecord) -> str:
        async with self._connection() as conn:
            await conn.execute(
                """
                INSERT INTO approvals (
                    tenant_id, approval_id, trace_id, agent_id, agent_version, requester_id,
                    tool_name, idempotency_key, status, created_at, decided_at, decided_by,
                    executed_at, payload_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (tenant_id, approval_id) DO UPDATE SET
                    status = EXCLUDED.status,
                    decided_at = EXCLUDED.decided_at,
                    decided_by = EXCLUDED.decided_by,
                    executed_at = EXCLUDED.executed_at,
                    payload_json = EXCLUDED.payload_json
                """,
                (
                    self.tenant_id,
                    record.approval_id,
                    record.trace_id,
                    record.agent_id,
                    record.agent_version,
                    record.requester_id,
                    record.tool_name,
                    record.idempotency_key,
                    record.status,
                    record.created_at,
                    record.decided_at,
                    record.decided_by,
                    record.executed_at,
                    record.model_dump_json(),
                ),
            )
            await conn.commit()
        await self.alog_audit_event(
            "hitl_approval_created",
            {"approval_id": record.approval_id, "trace_id": record.trace_id, "tool_name": record.tool_name},
        )
        return record.approval_id

    async def aget_approval(self, approval_id: str) -> HITLApprovalRecord | None:
        async with self._connection() as conn:
            cur = await conn.execute(
                "SELECT payload_json FROM approvals WHERE tenant_id = %s AND approval_id = %s",
                (self.tenant_id, approval_id),
            )
            row = await cur.fetchone()
        if row is None:
            return None
        return HITLApprovalRecord.model_validate_json(_decode_json_field(row["payload_json"]))

    async def alist_approvals(
        self, *, status: str | None = None
    ) -> list[HITLApprovalRecord]:
        async with self._connection() as conn:
            if status:
                cur = await conn.execute(
                    "SELECT payload_json FROM approvals "
                    "WHERE tenant_id = %s AND status = %s ORDER BY created_at DESC",
                    (self.tenant_id, status),
                )
            else:
                cur = await conn.execute(
                    "SELECT payload_json FROM approvals WHERE tenant_id = %s ORDER BY created_at DESC",
                    (self.tenant_id,),
                )
            rows = await cur.fetchall()
        return [
            HITLApprovalRecord.model_validate_json(_decode_json_field(r["payload_json"]))
            for r in rows
        ]

    async def adecide_approval(
        self,
        approval_id: str,
        *,
        approver_id: str,
        decision: Literal["approved", "rejected"],
        notes: str = "",
    ) -> HITLApprovalRecord:
        record = await self.aget_approval(approval_id)
        if record is None:
            raise KeyError(f"Approval record not found: {approval_id}")
        if record.status != "pending":
            raise ValueError(f"Approval '{approval_id}' is already '{record.status}'.")
        if approver_id.strip().lower() == record.requester_id.strip().lower():
            raise PermissionError(
                f"Four-eyes violation: approver '{approver_id}' cannot decide own approval '{approval_id}'."
            )
        now_iso = utc_now_iso()
        updated = record.model_copy(
            update={
                "status": decision,
                "decided_at": now_iso,
                "decided_by": approver_id,
                "decision_notes": notes,
            }
        )
        async with self._connection() as conn:
            cur = await conn.execute(
                "UPDATE approvals SET status = %s, decided_at = %s, decided_by = %s, "
                "payload_json = %s::jsonb WHERE tenant_id = %s AND approval_id = %s AND status = 'pending'",
                (decision, now_iso, approver_id, updated.model_dump_json(), self.tenant_id, approval_id),
            )
            if cur.rowcount == 0:
                await conn.rollback()
                raise ValueError(f"Approval '{approval_id}' was already decided concurrently.")
            await conn.commit()
        await self.alog_audit_event(
            f"hitl_approval_{decision}",
            {"approval_id": approval_id, "actor_id": approver_id, "requester_id": record.requester_id},
        )
        return updated

    async def amark_approval_executed(
        self,
        approval_id: str,
        *,
        actor_id: str,
        result: Any,
    ) -> HITLApprovalRecord:
        record = await self.aget_approval(approval_id)
        if record is None:
            raise KeyError(f"Approval record not found: {approval_id}")
        if record.status != "approved":
            raise ValueError(f"Cannot execute approval '{approval_id}' with status '{record.status}'.")
        if record.executed_at is not None:
            raise ValueError(f"Approval '{approval_id}' already executed.")
        now_iso = utc_now_iso()
        updated = record.model_copy(update={"executed_at": now_iso, "execution_result": result})
        async with self._connection() as conn:
            await conn.execute(
                "UPDATE approvals SET executed_at = %s, payload_json = %s::jsonb "
                "WHERE tenant_id = %s AND approval_id = %s",
                (now_iso, updated.model_dump_json(), self.tenant_id, approval_id),
            )
            await conn.commit()
        await self.alog_audit_event(
            "hitl_approval_executed",
            {"approval_id": approval_id, "actor_id": actor_id, "idempotency_key": record.idempotency_key},
        )
        return updated

    async def asave_aa_calibration(self, record: AACalibrationRecord) -> str:
        async with self._connection() as conn:
            await conn.execute(
                """
                INSERT INTO aa_calibrations (
                    tenant_id, calibration_key, agent_id, evaluator_digest, judge_model,
                    noise_floor, created_at, payload_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (tenant_id, calibration_key) DO UPDATE SET
                    noise_floor = EXCLUDED.noise_floor,
                    payload_json = EXCLUDED.payload_json
                """,
                (
                    self.tenant_id,
                    record.calibration_key,
                    record.agent_id,
                    record.evaluator_digest,
                    record.judge_model,
                    record.noise_floor,
                    record.created_at,
                    record.model_dump_json(),
                ),
            )
            await conn.commit()
        await self.alog_audit_event(
            "aa_calibration_recorded",
            {"calibration_key": record.calibration_key, "noise_floor": record.noise_floor},
        )
        return record.calibration_key

    async def aget_aa_calibration(
        self, *, agent_id: str, evaluator_digest: str, judge_model: str
    ) -> AACalibrationRecord | None:
        key = f"{agent_id}:{evaluator_digest}:{judge_model}"
        async with self._connection() as conn:
            cur = await conn.execute(
                "SELECT payload_json FROM aa_calibrations "
                "WHERE tenant_id = %s AND calibration_key = %s",
                (self.tenant_id, key),
            )
            row = await cur.fetchone()
        if row is None:
            return None
        return AACalibrationRecord.model_validate_json(_decode_json_field(row["payload_json"]))

    async def acompute_judge_human_agreement(self) -> dict[str, dict[str, float]]:
        reviewed = await self.alist_calibration_items(status="reviewed")
        deltas: dict[str, list[float]] = {}
        matches: dict[str, list[int]] = {}
        for item in reviewed:
            if not item.human_scores:
                continue
            jmap = {r.verifier_id: r.score for r in item.verifier_results if not r.skipped}
            for vid, hs in item.human_scores.items():
                if vid not in jmap:
                    continue
                diff = abs(jmap[vid] - hs)
                deltas.setdefault(vid, []).append(diff)
                matches.setdefault(vid, []).append(1 if diff <= 0.25 else 0)
        return {
            vid: {
                "samples": float(len(errs)),
                "mae": round(sum(errs) / len(errs), 4),
                "within_0_25_rate": round(sum(matches[vid]) / len(errs), 4),
            }
            for vid, errs in deltas.items()
        }

    # ------------------------------------------------------------------
    # Retention & Per-User GDPR Erasure (never modifies audit_events!)
    # ------------------------------------------------------------------

    async def aapply_retention_policy(
        self, policy: RetentionPolicy, *, now: datetime | None = None
    ) -> RetentionReport:
        ref = now or datetime.now(timezone.utc)
        cutoffs = {
            "production": (ref - timedelta(days=policy.production_days)).isoformat(),
            "offline_eval": (ref - timedelta(days=policy.offline_eval_days)).isoformat(),
            "staging": (ref - timedelta(days=policy.staging_days)).isoformat(),
        }
        t_n = e_n = r_n = c_n = 0
        async with self._connection() as conn:
            expired: list[str] = []
            for env_name, cutoff in cutoffs.items():
                cur = await conn.execute(
                    "SELECT DISTINCT trace_id FROM trace_revisions "
                    "WHERE tenant_id = %s AND environment = %s AND timestamp < %s",
                    (self.tenant_id, env_name, cutoff),
                )
                expired.extend(str(r["trace_id"]) for r in await cur.fetchall())
            for tid in sorted(set(expired)):
                t_n += (
                    await conn.execute(
                        "DELETE FROM trace_revisions WHERE tenant_id = %s AND trace_id = %s",
                        (self.tenant_id, tid),
                    )
                ).rowcount
                e_n += (
                    await conn.execute(
                        "DELETE FROM evaluations WHERE tenant_id = %s AND trace_id = %s",
                        (self.tenant_id, tid),
                    )
                ).rowcount
                r_n += (
                    await conn.execute(
                        "DELETE FROM regression_queue WHERE tenant_id = %s AND trace_id = %s",
                        (self.tenant_id, tid),
                    )
                ).rowcount
                c_n += (
                    await conn.execute(
                        "DELETE FROM calibration_queue WHERE tenant_id = %s AND trace_id = %s",
                        (self.tenant_id, tid),
                    )
                ).rowcount
            await conn.commit()
        await self.alog_audit_event(
            "retention_applied",
            {"traces_purged": t_n, "evaluations_purged": e_n, "policy": policy.model_dump(mode="json")},
        )
        return RetentionReport(
            traces_purged=t_n,
            evaluations_purged=e_n,
            regressions_purged=r_n,
            calibrations_purged=c_n,
        )

    async def aerase_user_data(
        self,
        user_id: str,
        *,
        actor_id: str,
        reason: str = "GDPR erasure request",
    ) -> ErasureReport:
        uid_norm = user_id.strip()
        uid_hash = hashlib.sha256(uid_norm.encode()).hexdigest()
        t_n = e_n = r_n = c_n = 0
        async with self._connection() as conn:
            cur = await conn.execute(
                "SELECT DISTINCT trace_id FROM trace_revisions "
                "WHERE tenant_id = %s AND user_id = %s",
                (self.tenant_id, uid_norm),
            )
            tids = [str(r["trace_id"]) for r in await cur.fetchall()]
            for tid in tids:
                t_n += (
                    await conn.execute(
                        "DELETE FROM trace_revisions WHERE tenant_id = %s AND trace_id = %s",
                        (self.tenant_id, tid),
                    )
                ).rowcount
                e_n += (
                    await conn.execute(
                        "DELETE FROM evaluations WHERE tenant_id = %s AND trace_id = %s",
                        (self.tenant_id, tid),
                    )
                ).rowcount
                r_n += (
                    await conn.execute(
                        "DELETE FROM regression_queue WHERE tenant_id = %s AND trace_id = %s",
                        (self.tenant_id, tid),
                    )
                ).rowcount
                c_n += (
                    await conn.execute(
                        "DELETE FROM calibration_queue WHERE tenant_id = %s AND trace_id = %s",
                        (self.tenant_id, tid),
                    )
                ).rowcount
            await conn.commit()
        await self.alog_audit_event(
            "user_erasure_completed",
            {
                "user_id_hash": uid_hash,
                "actor_id": actor_id,
                "reason": reason,
                "traces_erased": t_n,
            },
        )
        chain = await self.averify_audit_chain()
        return ErasureReport(
            user_id_hash=uid_hash,
            traces_erased=t_n,
            evaluations_erased=e_n,
            regressions_erased=r_n,
            calibrations_erased=c_n,
            audit_chain_intact=chain.valid,
        )

    # ------------------------------------------------------------------
    # Sync ABC shims (delegate to async methods when called outside loop)
    # ------------------------------------------------------------------

    def save_trace(self, bundle: ExecutionBundle, *, redact_pii: bool | None = None) -> str:
        return _run_sync(self.asave_trace(bundle, redact_pii=redact_pii))

    def get_trace(self, trace_id: str) -> ExecutionBundle | None:
        return _run_sync(self.aget_trace(trace_id))

    def get_trace_revisions(self, trace_id: str) -> list[ExecutionBundle]:
        return _run_sync(self.aget_trace_revisions(trace_id))

    def list_traces(
        self, *, agent_version: str | None = None, limit: int = 100
    ) -> list[ExecutionBundle]:
        return _run_sync(self.alist_traces(agent_version=agent_version, limit=limit))

    def save_evaluation(
        self,
        record: EvaluationRecord,
        *,
        bundle: ExecutionBundle | None = None,
        calibration_sample_rate: float = 0.0,
    ) -> str:
        return _run_sync(
            self.asave_evaluation(
                record, bundle=bundle, calibration_sample_rate=calibration_sample_rate
            )
        )

    def get_evaluations(self, trace_id: str) -> list[EvaluationRecord]:
        return _run_sync(self.aget_evaluations(trace_id))

    def enqueue_regression_candidate(self, candidate: RegressionCandidate) -> str:
        return _run_sync(self.aenqueue_regression_candidate(candidate))

    def list_regression_candidates(
        self, *, include_promoted: bool = False
    ) -> list[RegressionCandidate]:
        return _run_sync(self.alist_regression_candidates(include_promoted=include_promoted))

    def review_regression_candidate(
        self,
        candidate_id: str,
        *,
        reviewer_id: str,
        decision: Literal["approved", "rejected"],
        notes: str = "",
    ) -> RegressionCandidate:
        return _run_sync(
            self.areview_regression_candidate(
                candidate_id, reviewer_id=reviewer_id, decision=decision, notes=notes
            )
        )

    def list_calibration_items(self, *, status: str | None = None) -> list[CalibrationAuditItem]:
        return _run_sync(self.alist_calibration_items(status=status))

    def record_human_calibration(
        self,
        audit_id: str,
        human_scores: dict[str, float],
        reviewer_notes: str = "",
        *,
        actor_id: str = "system",
    ) -> CalibrationAuditItem:
        return _run_sync(
            self.arecord_human_calibration(
                audit_id, human_scores, reviewer_notes, actor_id=actor_id
            )
        )

    def create_approval(self, record: HITLApprovalRecord) -> str:
        return _run_sync(self.acreate_approval(record))

    def get_approval(self, approval_id: str) -> HITLApprovalRecord | None:
        return _run_sync(self.aget_approval(approval_id))

    def list_approvals(self, *, status: str | None = None) -> list[HITLApprovalRecord]:
        return _run_sync(self.alist_approvals(status=status))

    def decide_approval(
        self,
        approval_id: str,
        *,
        approver_id: str,
        decision: Literal["approved", "rejected"],
        notes: str = "",
    ) -> HITLApprovalRecord:
        return _run_sync(
            self.adecide_approval(
                approval_id, approver_id=approver_id, decision=decision, notes=notes
            )
        )

    def mark_approval_executed(
        self, approval_id: str, *, actor_id: str, result: Any
    ) -> HITLApprovalRecord:
        return _run_sync(self.amark_approval_executed(approval_id, actor_id=actor_id, result=result))

    def log_audit_event(self, event_type: str, payload: dict[str, Any]) -> None:
        _run_sync(self.alog_audit_event(event_type, payload))

    def verify_audit_chain(self) -> AuditChainVerification:
        return _run_sync(self.averify_audit_chain())

    # ------------------------------------------------------------------
    # Wave D4/D5: Cursor Pagination, Pure SQL Counts & Approval Metrics
    # ------------------------------------------------------------------

    async def aget_dashboard_counts(self) -> DashboardCounts:
        async with self._connection() as conn:
            t_cur = await conn.execute(
                "SELECT COUNT(DISTINCT trace_id) AS c FROM trace_revisions WHERE tenant_id = %s",
                (self.tenant_id,),
            )
            traces_cnt = int((await t_cur.fetchone())["c"])
            d_cur = await conn.execute(
                """
                SELECT COUNT(*) AS c
                FROM trace_revisions tr
                INNER JOIN (
                    SELECT trace_id, MAX(revision) AS max_rev
                    FROM trace_revisions WHERE tenant_id = %s GROUP BY trace_id
                ) m ON tr.trace_id = m.trace_id AND tr.revision = m.max_rev
                WHERE tr.tenant_id = %s AND tr.assurance_level <> 'full'
                """,
                (self.tenant_id, self.tenant_id),
            )
            degraded_cnt = int((await d_cur.fetchone())["c"])
            e_cur = await conn.execute(
                "SELECT COUNT(DISTINCT trace_id) AS c FROM evaluations "
                "WHERE tenant_id = %s AND (CAST(payload_json AS TEXT) LIKE %s OR CAST(payload_json AS TEXT) LIKE %s)",
                (self.tenant_id, '%"has_verifier_errors":true%', '%"has_verifier_errors": true%'),
            )
            verr_cnt = int((await e_cur.fetchone())["c"])
            r_cur = await conn.execute(
                "SELECT COUNT(*) AS c FROM regression_queue "
                "WHERE tenant_id = %s AND promoted_to_suite = %s",
                (self.tenant_id, False),
            )
            pending_reg = int((await r_cur.fetchone())["c"])
            c_cur = await conn.execute(
                "SELECT COUNT(*) AS c FROM calibration_queue "
                "WHERE tenant_id = %s AND status = 'pending'",
                (self.tenant_id,),
            )
            pending_cal = int((await c_cur.fetchone())["c"])
            a_cur = await conn.execute(
                "SELECT COUNT(*) AS c FROM approvals "
                "WHERE tenant_id = %s AND status = 'pending'",
                (self.tenant_id,),
            )
            pending_app = int((await a_cur.fetchone())["c"])
        return DashboardCounts(
            traces_count=traces_cnt,
            degraded_traces_count=degraded_cnt,
            verifier_error_traces_count=verr_cnt,
            pending_regressions=pending_reg,
            pending_calibrations=pending_cal,
            pending_approvals=pending_app,
        )

    def get_dashboard_counts(self) -> DashboardCounts:
        return _run_sync(self.aget_dashboard_counts())

    async def acompute_approval_metrics(self) -> ApprovalMetrics:
        now_iso = utc_now_iso()
        async with self._connection() as conn:
            p_cur = await conn.execute(
                "SELECT approval_id, payload_json FROM approvals "
                "WHERE tenant_id = %s AND status = 'pending'",
                (self.tenant_id,),
            )
            for prow in await p_cur.fetchall():
                rec = HITLApprovalRecord.model_validate_json(_decode_json_field(prow["payload_json"]))
                if rec.expires_at and rec.expires_at < now_iso:
                    expired = rec.model_copy(update={"status": "expired"})
                    await conn.execute(
                        "UPDATE approvals SET status = 'expired', payload_json = %s::jsonb "
                        "WHERE tenant_id = %s AND approval_id = %s",
                        (expired.model_dump_json(), self.tenant_id, rec.approval_id),
                    )
            await conn.commit()

            c_cur = await conn.execute(
                "SELECT status, COUNT(*) AS c FROM approvals WHERE tenant_id = %s GROUP BY status",
                (self.tenant_id,),
            )
            counts = {str(r["status"]): int(r["c"]) for r in await c_cur.fetchall()}
            ex_cur = await conn.execute(
                "SELECT COUNT(*) AS c FROM approvals "
                "WHERE tenant_id = %s AND executed_at IS NOT NULL",
                (self.tenant_id,),
            )
            executed = int((await ex_cur.fetchone())["c"])
            d_cur = await conn.execute(
                "SELECT created_at, decided_at FROM approvals "
                "WHERE tenant_id = %s AND decided_at IS NOT NULL",
                (self.tenant_id,),
            )
            decided_rows = await d_cur.fetchall()

        latencies: list[float] = []
        for drow in decided_rows:
            try:
                t_c = datetime.fromisoformat(str(drow["created_at"]))
                t_d = datetime.fromisoformat(str(drow["decided_at"]))
                latencies.append(max(0.0, (t_d - t_c).total_seconds()))
            except ValueError:
                continue
        latencies.sort()
        mean_lat = round(sum(latencies) / len(latencies), 2) if latencies else None
        p95_lat = (
            round(latencies[min(len(latencies) - 1, int(0.95 * (len(latencies) - 1)))], 2)
            if latencies
            else None
        )
        return ApprovalMetrics(
            pending=counts.get("pending", 0),
            approved=counts.get("approved", 0),
            rejected=counts.get("rejected", 0),
            expired=counts.get("expired", 0),
            executed=executed,
            mean_approval_latency_seconds=mean_lat,
            p95_approval_latency_seconds=p95_lat,
        )

    def compute_approval_metrics(self) -> ApprovalMetrics:
        return _run_sync(self.acompute_approval_metrics())

    async def alist_traces_page(
        self,
        *,
        cursor: str | None = None,
        limit: int = 25,
        agent_id: str | None = None,
        agent_version: str | None = None,
        degraded_only: bool = False,
        verifier_errors_only: bool = False,
        has_approval_only: bool = False,
    ) -> TracePageResponse:
        page_limit = max(1, min(200, int(limit)))
        base_cte = """
            WITH latest_traces AS (
                SELECT tr.*
                FROM trace_revisions tr
                INNER JOIN (
                    SELECT trace_id, MAX(revision) AS max_rev
                    FROM trace_revisions
                    WHERE tenant_id = %s
                    GROUP BY trace_id
                ) m ON tr.trace_id = m.trace_id AND tr.revision = m.max_rev
                WHERE tr.tenant_id = %s
            )
        """
        filter_clauses: list[str] = ["1=1"]
        filter_params: list[Any] = [self.tenant_id, self.tenant_id]
        if agent_id:
            filter_clauses.append("lt.agent_id = %s")
            filter_params.append(agent_id)
        if agent_version:
            filter_clauses.append("lt.agent_version = %s")
            filter_params.append(agent_version)
        if degraded_only:
            filter_clauses.append("lt.assurance_level <> 'full'")
        if verifier_errors_only:
            filter_clauses.append(
                "EXISTS (SELECT 1 FROM evaluations ev WHERE ev.tenant_id = %s "
                "AND ev.trace_id = lt.trace_id "
                "AND (CAST(ev.payload_json AS TEXT) LIKE %s OR CAST(ev.payload_json AS TEXT) LIKE %s))"
            )
            filter_params.extend(
                [self.tenant_id, '%"has_verifier_errors":true%', '%"has_verifier_errors": true%']
            )
        if has_approval_only:
            filter_clauses.append(
                "EXISTS (SELECT 1 FROM approvals ap WHERE ap.tenant_id = %s AND ap.trace_id = lt.trace_id)"
            )
            filter_params.append(self.tenant_id)

        where_base = " AND ".join(filter_clauses)
        cursor_clause = ""
        page_params = list(filter_params)
        if cursor:
            c_ts, c_tid = decode_trace_cursor(cursor)
            cursor_clause = " AND (lt.timestamp < %s OR (lt.timestamp = %s AND lt.trace_id < %s))"
            page_params.extend([c_ts, c_ts, c_tid])
        page_params.append(page_limit + 1)

        async with self._connection() as conn:
            cnt_cur = await conn.execute(
                f"{base_cte} SELECT COUNT(*) AS c FROM latest_traces lt WHERE {where_base}",
                tuple(filter_params),
            )
            total_count = int((await cnt_cur.fetchone())["c"])
            row_cur = await conn.execute(
                f"""
                {base_cte}
                SELECT lt.trace_id, lt.timestamp, lt.payload_json
                FROM latest_traces lt
                WHERE {where_base}{cursor_clause}
                ORDER BY lt.timestamp DESC, lt.trace_id DESC
                LIMIT %s
                """,
                tuple(page_params),
            )
            rows = await row_cur.fetchall()

            has_more = len(rows) > page_limit
            page_rows = rows[:page_limit]
            trace_ids = [str(r["trace_id"]) for r in page_rows]

            latest_eval_by_tid: dict[str, EvaluationRecord] = {}
            err_tids: set[str] = set()
            approval_counts: dict[str, tuple[int, int]] = {}
            if trace_ids:
                ph = ",".join("%s" for _ in trace_ids)
                ev_cur = await conn.execute(
                    f"SELECT trace_id, timestamp, payload_json FROM evaluations "
                    f"WHERE tenant_id = %s AND trace_id IN ({ph}) ORDER BY timestamp ASC",
                    (self.tenant_id, *trace_ids),
                )
                for er in await ev_cur.fetchall():
                    ev = EvaluationRecord.model_validate_json(_decode_json_field(er["payload_json"]))
                    latest_eval_by_tid[ev.trace_id] = ev
                    if ev.has_verifier_errors:
                        err_tids.add(ev.trace_id)

                ap_cur = await conn.execute(
                    f"""
                    SELECT trace_id,
                           COUNT(*) AS total_ap,
                           SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) AS pending_ap
                    FROM approvals
                    WHERE tenant_id = %s AND trace_id IN ({ph})
                    GROUP BY trace_id
                    """,
                    (self.tenant_id, *trace_ids),
                )
                for ar in await ap_cur.fetchall():
                    approval_counts[str(ar["trace_id"])] = (
                        int(ar["pending_ap"] or 0),
                        int(ar["total_ap"] or 0),
                    )

        items: list[TracePageItem] = []
        for r in page_rows:
            bundle = ExecutionBundle.model_validate_json(_decode_json_field(r["payload_json"]))
            pend_ap, tot_ap = approval_counts.get(bundle.trace_id, (0, 0))
            items.append(
                TracePageItem(
                    bundle=bundle,
                    latest_eval=latest_eval_by_tid.get(bundle.trace_id),
                    has_verifier_errors=(bundle.trace_id in err_tids),
                    pending_approvals=pend_ap,
                    total_approvals=tot_ap,
                )
            )

        next_cursor = (
            encode_trace_cursor(str(page_rows[-1]["timestamp"]), str(page_rows[-1]["trace_id"]))
            if has_more and page_rows
            else None
        )
        return TracePageResponse(
            items=items,
            next_cursor=next_cursor,
            has_more=has_more,
            total_count=total_count,
        )

    def list_traces_page(
        self,
        *,
        cursor: str | None = None,
        limit: int = 25,
        agent_id: str | None = None,
        agent_version: str | None = None,
        degraded_only: bool = False,
        verifier_errors_only: bool = False,
        has_approval_only: bool = False,
    ) -> TracePageResponse:
        return _run_sync(
            self.alist_traces_page(
                cursor=cursor,
                limit=limit,
                agent_id=agent_id,
                agent_version=agent_version,
                degraded_only=degraded_only,
                verifier_errors_only=verifier_errors_only,
                has_approval_only=has_approval_only,
            )
        )
