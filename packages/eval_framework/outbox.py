"""Bounded Durable Local Outbox Spool + Async Background Shipper (Phase 4 Wave B — Item B3).

Guarantees Design Decisions #5 and #6:
- **Online path never depends on infrastructure**: Online writes (`asave_trace`,
  `asave_evaluation`, `aenqueue_regression_candidate`, `alog_audit_event`) write only
  to a fast local SQLite WAL spool so killing Postgres mid-load causes ZERO failed
  user requests and ZERO data loss within configured spool bounds.
- **Redact before egress**: `OutboxTraceStore` runs `PIIRedactor` in-process BEFORE
  enqueuing payloads into the spool, ensuring raw PII never leaves the process.
- **Bounded capacity + drop policy + alert**: Enforces `max_entries` and `max_bytes`
  with configurable `drop_policy` (`drop_oldest` or `drop_newest`), fires an alert
  callback, logs a structured warning, and increments the OTel drop metric when full.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from eval_framework.pii_redactor import PIIRedactor
from eval_framework.schemas import (
    AACalibrationRecord,
    ApprovalMetrics,
    AuditChainVerification,
    CalibrationAuditItem,
    DashboardCounts,
    ErasureReport,
    EvaluationRecord,
    ExecutionBundle,
    HITLApprovalRecord,
    RegressionCandidate,
    RetentionPolicy,
    RetentionReport,
    TracePageResponse,
    utc_now_iso,
)
from eval_framework.trace_store import TraceStore, sanitize_audit_payload

logger = logging.getLogger(__name__)

DropPolicy = Literal["drop_oldest", "drop_newest"]
SpoolAlertCallback = Callable[[dict[str, Any]], None]


class OutboxStats(BaseModel):
    """Snapshot of durable outbox spool health and counters."""

    pending_entries: int = 0
    pending_bytes: int = 0
    max_entries: int = 1000
    max_bytes: int = 10 * 1024 * 1024
    drop_policy: DropPolicy = "drop_oldest"
    dropped_count: int = 0
    shipped_count: int = 0
    failed_attempts: int = 0


@dataclass(frozen=True)
class OutboxEntry:
    seq: int
    created_at: str
    op_type: str
    payload: dict[str, Any]
    size_bytes: int
    attempts: int


class DurableOutboxSpool:
    """Bounded, crash-safe local SQLite WAL spool for async shipping."""

    def __init__(
        self,
        spool_dir: Path | str,
        *,
        max_entries: int = 1000,
        max_bytes: int = 10 * 1024 * 1024,
        drop_policy: DropPolicy = "drop_oldest",
        on_spool_full: SpoolAlertCallback | None = None,
    ) -> None:
        self.spool_dir = Path(spool_dir)
        self.spool_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.spool_dir / "outbox_spool.db"
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(256, int(max_bytes))
        self.drop_policy: DropPolicy = drop_policy
        self._on_spool_full = on_spool_full
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._dropped_count = 0
        self._shipped_count = 0
        self._failed_attempts = 0
        self._init_schema()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=15000")
            self._conn = conn
        return self._conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                with contextlib.suppress(sqlite3.Error):
                    self._conn.close()
                self._conn = None

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._get_conn()
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS outbox_entries (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    op_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.commit()

    def _emit_full_alert(
        self,
        *,
        reason: str,
        dropped: int,
        pending_entries: int,
        pending_bytes: int,
        op_type: str,
    ) -> None:
        alert_payload = {
            "alert": "outbox_spool_full",
            "reason": reason,
            "drop_policy": self.drop_policy,
            "dropped_entries": dropped,
            "total_dropped": self._dropped_count,
            "pending_entries": pending_entries,
            "pending_bytes": pending_bytes,
            "max_entries": self.max_entries,
            "max_bytes": self.max_bytes,
            "op_type": op_type,
            "timestamp": utc_now_iso(),
        }
        logger.warning(
            "Outbox spool full (%s): policy=%s dropped=%d pending=%d/%d bytes=%d/%d",
            reason,
            self.drop_policy,
            dropped,
            pending_entries,
            self.max_entries,
            pending_bytes,
            self.max_bytes,
        )
        # Emit OTel counter if telemetry is active
        try:
            from eval_framework.telemetry import get_telemetry

            get_telemetry().record_outbox_drop(
                count=dropped, policy=self.drop_policy, reason=reason
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Telemetry outbox drop recording skipped: %s", exc)
        if self._on_spool_full is not None:
            try:
                self._on_spool_full(alert_payload)
            except Exception:
                logger.exception("on_spool_full alert callback raised an error.")

    def enqueue(self, op_type: str, payload: dict[str, Any]) -> bool:
        """Append one entry to the bounded local spool. Returns False if dropped."""
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        size_bytes = len(payload_json.encode("utf-8"))

        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(size_bytes), 0) AS total_bytes "
                "FROM outbox_entries"
            ).fetchone()
            cur_count = int(row["cnt"])
            cur_bytes = int(row["total_bytes"])

            # Single payload larger than entire max_bytes cap cannot fit
            if size_bytes > self.max_bytes:
                self._dropped_count += 1
                self._emit_full_alert(
                    reason="entry_exceeds_max_bytes",
                    dropped=1,
                    pending_entries=cur_count,
                    pending_bytes=cur_bytes,
                    op_type=op_type,
                )
                return False

            exceeds_entries = (cur_count + 1) > self.max_entries
            exceeds_bytes = (cur_bytes + size_bytes) > self.max_bytes

            if exceeds_entries or exceeds_bytes:
                reason = "max_entries_exceeded" if exceeds_entries else "max_bytes_exceeded"
                if self.drop_policy == "drop_newest":
                    self._dropped_count += 1
                    self._emit_full_alert(
                        reason=reason,
                        dropped=1,
                        pending_entries=cur_count,
                        pending_bytes=cur_bytes,
                        op_type=op_type,
                    )
                    return False

                # drop_oldest: evict oldest entries until the new entry fits within bounds
                evicted = 0
                oldest_rows = conn.execute(
                    "SELECT seq, size_bytes FROM outbox_entries ORDER BY seq ASC"
                ).fetchall()
                evict_seqs: list[int] = []
                for old in oldest_rows:
                    if (cur_count - evicted + 1) <= self.max_entries and (
                        cur_bytes + size_bytes
                    ) <= self.max_bytes:
                        break
                    evict_seqs.append(int(old["seq"]))
                    cur_bytes -= int(old["size_bytes"])
                    evicted += 1
                if evict_seqs:
                    placeholders = ",".join("?" for _ in evict_seqs)
                    conn.execute(
                        f"DELETE FROM outbox_entries WHERE seq IN ({placeholders})",
                        evict_seqs,
                    )
                    self._dropped_count += evicted
                    self._emit_full_alert(
                        reason=reason,
                        dropped=evicted,
                        pending_entries=cur_count - evicted,
                        pending_bytes=cur_bytes,
                        op_type=op_type,
                    )

            conn.execute(
                """
                INSERT INTO outbox_entries (created_at, op_type, payload_json, size_bytes)
                VALUES (?, ?, ?, ?)
                """,
                (utc_now_iso(), op_type, payload_json, size_bytes),
            )
            conn.commit()
            return True

    def peek_batch(self, limit: int = 50) -> list[OutboxEntry]:
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                "SELECT seq, created_at, op_type, payload_json, size_bytes, attempts "
                "FROM outbox_entries ORDER BY seq ASC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            OutboxEntry(
                seq=int(r["seq"]),
                created_at=str(r["created_at"]),
                op_type=str(r["op_type"]),
                payload=json.loads(r["payload_json"]),
                size_bytes=int(r["size_bytes"]),
                attempts=int(r["attempts"]),
            )
            for r in rows
        ]

    def ack(self, seqs: list[int]) -> None:
        if not seqs:
            return
        with self._lock:
            conn = self._get_conn()
            placeholders = ",".join("?" for _ in seqs)
            cur = conn.execute(
                f"DELETE FROM outbox_entries WHERE seq IN ({placeholders})", seqs
            )
            conn.commit()
            self._shipped_count += cur.rowcount

    def nack(self, seq: int, error: str) -> None:
        with self._lock:
            conn = self._get_conn()
            conn.execute(
                "UPDATE outbox_entries SET attempts = attempts + 1, last_error = ? WHERE seq = ?",
                (error[:500], seq),
            )
            conn.commit()
            self._failed_attempts += 1

    def stats(self) -> OutboxStats:
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(size_bytes), 0) AS total_bytes "
                "FROM outbox_entries"
            ).fetchone()
        return OutboxStats(
            pending_entries=int(row["cnt"]),
            pending_bytes=int(row["total_bytes"]),
            max_entries=self.max_entries,
            max_bytes=self.max_bytes,
            drop_policy=self.drop_policy,
            dropped_count=self._dropped_count,
            shipped_count=self._shipped_count,
            failed_attempts=self._failed_attempts,
        )


class OutboxShipper:
    """Async background shipper forwarding spooled writes to the downstream TraceStore."""

    def __init__(
        self,
        spool: DurableOutboxSpool,
        downstream: TraceStore,
        *,
        poll_interval_seconds: float = 0.25,
        batch_size: int = 50,
        max_backoff_seconds: float = 5.0,
    ) -> None:
        self.spool = spool
        self.downstream = downstream
        self.poll_interval_seconds = max(0.05, poll_interval_seconds)
        self.batch_size = max(1, batch_size)
        self.max_backoff_seconds = max(0.5, max_backoff_seconds)
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._flush_lock = asyncio.Lock()

    async def _ship_entry(self, entry: OutboxEntry) -> None:
        op = entry.op_type
        p = entry.payload
        if op == "save_trace":
            bundle = ExecutionBundle.model_validate(p["bundle"])
            # Already redacted before spooling; avoid double-redacting hashes
            await self.downstream.asave_trace(bundle, redact_pii=False)
        elif op == "save_evaluation":
            record = EvaluationRecord.model_validate(p["record"])
            bundle = ExecutionBundle.model_validate(p["bundle"]) if p.get("bundle") else None
            rate = float(p.get("calibration_sample_rate", 0.0))
            await self.downstream.asave_evaluation(
                record, bundle=bundle, calibration_sample_rate=rate
            )
        elif op == "enqueue_regression":
            cand = RegressionCandidate.model_validate(p["candidate"])
            await self.downstream.aenqueue_regression_candidate(cand)
        elif op == "log_audit_event":
            await self.downstream.alog_audit_event(str(p["event_type"]), dict(p["payload"]))
        else:
            logger.warning("Unknown outbox op_type '%s' (seq=%d); discarding.", op, entry.seq)

    async def flush_once(self) -> int:
        """Attempt to ship up to `batch_size` spooled entries in FIFO order."""
        async with self._flush_lock:
            entries = await asyncio.to_thread(self.spool.peek_batch, self.batch_size)
            shipped = 0
            for entry in entries:
                try:
                    await self._ship_entry(entry)
                except Exception as exc:  # noqa: BLE001 - downstream outage is expected
                    logger.warning(
                        "Outbox shipper deferred seq=%d (%s) due to downstream error: %s",
                        entry.seq,
                        entry.op_type,
                        exc,
                    )
                    await asyncio.to_thread(self.spool.nack, entry.seq, str(exc))
                    break
                else:
                    await asyncio.to_thread(self.spool.ack, [entry.seq])
                    shipped += 1
            return shipped

    async def drain(self, *, timeout_seconds: float = 10.0) -> int:
        """Actively flush until the spool is empty or timeout/downstream failure occurs."""
        total = 0
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            stats = await asyncio.to_thread(self.spool.stats)
            if stats.pending_entries == 0:
                break
            shipped = await self.flush_once()
            total += shipped
            if shipped == 0:
                break
        return total

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="eval_outbox_shipper")

    async def stop(self, *, drain_timeout_seconds: float = 5.0) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        await self.drain(timeout_seconds=drain_timeout_seconds)

    async def _run_loop(self) -> None:
        backoff = self.poll_interval_seconds
        while not self._stop_event.is_set():
            try:
                stats = await asyncio.to_thread(self.spool.stats)
                if stats.pending_entries > 0:
                    shipped = await self.flush_once()
                    if shipped > 0:
                        backoff = self.poll_interval_seconds
                        continue
                    backoff = min(self.max_backoff_seconds, backoff * 2.0)
                else:
                    backoff = self.poll_interval_seconds
            except Exception:
                logger.exception("Outbox shipper background loop error.")
                backoff = min(self.max_backoff_seconds, backoff * 2.0)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)


class OutboxTraceStore(TraceStore):
    """TraceStore wrapper decoupling online writes from downstream Postgres/store outages."""

    def __init__(
        self,
        downstream: TraceStore,
        spool: DurableOutboxSpool,
        *,
        shipper: OutboxShipper | None = None,
        redactor: PIIRedactor | None = None,
    ) -> None:
        self.downstream = downstream
        self.spool = spool
        self.shipper = shipper or OutboxShipper(spool, downstream)
        self.redactor = redactor or PIIRedactor()

    def start_shipper(self) -> None:
        self.shipper.start()

    async def stop_shipper(self, *, drain_timeout_seconds: float = 5.0) -> None:
        await self.shipper.stop(drain_timeout_seconds=drain_timeout_seconds)

    async def flush_outbox(self) -> int:
        return await self.shipper.drain()

    def outbox_stats(self) -> OutboxStats:
        return self.spool.stats()

    def _redact_bundle(self, bundle: ExecutionBundle, redact_pii: bool | None) -> ExecutionBundle:
        should_redact = redact_pii if redact_pii is not None else (bundle.environment == "production")
        if not should_redact:
            return bundle
        redacted, _ = self.redactor.redact_bundle(bundle)
        return redacted

    # ------------------------------------------------------------------
    # Online writes: PII-redact in-process -> enqueue into local spool
    # ------------------------------------------------------------------

    def save_trace(self, bundle: ExecutionBundle, *, redact_pii: bool | None = None) -> str:
        safe_bundle = self._redact_bundle(bundle, redact_pii)
        self.spool.enqueue("save_trace", {"bundle": safe_bundle.model_dump(mode="json")})
        return bundle.trace_id

    async def asave_trace(self, bundle: ExecutionBundle, *, redact_pii: bool | None = None) -> str:
        return await asyncio.to_thread(self.save_trace, bundle, redact_pii=redact_pii)

    def save_evaluation(
        self,
        record: EvaluationRecord,
        *,
        bundle: ExecutionBundle | None = None,
        calibration_sample_rate: float = 0.0,
    ) -> str:
        safe_record = record.model_copy(
            update={
                "results": [
                    r.model_copy(update={"explanation": self.redactor.redact_text(r.explanation)[0]})
                    for r in record.results
                ]
            }
        )
        safe_bundle = self._redact_bundle(bundle, True) if bundle is not None else None
        self.spool.enqueue(
            "save_evaluation",
            {
                "record": safe_record.model_dump(mode="json"),
                "bundle": safe_bundle.model_dump(mode="json") if safe_bundle is not None else None,
                "calibration_sample_rate": calibration_sample_rate,
            },
        )
        return record.eval_id

    async def asave_evaluation(
        self,
        record: EvaluationRecord,
        *,
        bundle: ExecutionBundle | None = None,
        calibration_sample_rate: float = 0.0,
    ) -> str:
        return await asyncio.to_thread(
            self.save_evaluation,
            record,
            bundle=bundle,
            calibration_sample_rate=calibration_sample_rate,
        )

    def enqueue_regression_candidate(self, candidate: RegressionCandidate) -> str:
        safe_cand, _ = self.redactor.redact_candidate(candidate)
        self.spool.enqueue("enqueue_regression", {"candidate": safe_cand.model_dump(mode="json")})
        return candidate.candidate_id

    async def aenqueue_regression_candidate(self, candidate: RegressionCandidate) -> str:
        return await asyncio.to_thread(self.enqueue_regression_candidate, candidate)

    def log_audit_event(self, event_type: str, payload: dict[str, Any]) -> None:
        clean_payload = sanitize_audit_payload(payload)
        self.spool.enqueue(
            "log_audit_event", {"event_type": event_type, "payload": clean_payload}
        )

    async def alog_audit_event(self, event_type: str, payload: dict[str, Any]) -> None:
        await asyncio.to_thread(self.log_audit_event, event_type, payload)

    # ------------------------------------------------------------------
    # Reads & Control-plane mutations delegate to downstream
    # ------------------------------------------------------------------

    def get_trace(self, trace_id: str) -> ExecutionBundle | None:
        return self.downstream.get_trace(trace_id)

    async def aget_trace(self, trace_id: str) -> ExecutionBundle | None:
        return await self.downstream.aget_trace(trace_id)

    def get_trace_revisions(self, trace_id: str) -> list[ExecutionBundle]:
        return self.downstream.get_trace_revisions(trace_id)

    async def aget_trace_revisions(self, trace_id: str) -> list[ExecutionBundle]:
        return await self.downstream.aget_trace_revisions(trace_id)

    def list_traces(
        self, *, agent_version: str | None = None, limit: int = 100
    ) -> list[ExecutionBundle]:
        return self.downstream.list_traces(agent_version=agent_version, limit=limit)

    async def alist_traces(
        self, *, agent_version: str | None = None, limit: int = 100
    ) -> list[ExecutionBundle]:
        return await self.downstream.alist_traces(agent_version=agent_version, limit=limit)

    def get_evaluations(self, trace_id: str) -> list[EvaluationRecord]:
        return self.downstream.get_evaluations(trace_id)

    async def aget_evaluations(self, trace_id: str) -> list[EvaluationRecord]:
        return await self.downstream.aget_evaluations(trace_id)

    def list_regression_candidates(
        self, *, include_promoted: bool = False
    ) -> list[RegressionCandidate]:
        return self.downstream.list_regression_candidates(include_promoted=include_promoted)

    async def alist_regression_candidates(
        self, *, include_promoted: bool = False
    ) -> list[RegressionCandidate]:
        return await self.downstream.alist_regression_candidates(
            include_promoted=include_promoted
        )

    def review_regression_candidate(
        self,
        candidate_id: str,
        *,
        reviewer_id: str,
        decision: Literal["approved", "rejected"],
        notes: str = "",
    ) -> RegressionCandidate:
        return self.downstream.review_regression_candidate(
            candidate_id, reviewer_id=reviewer_id, decision=decision, notes=notes
        )

    async def areview_regression_candidate(
        self,
        candidate_id: str,
        *,
        reviewer_id: str,
        decision: Literal["approved", "rejected"],
        notes: str = "",
    ) -> RegressionCandidate:
        return await self.downstream.areview_regression_candidate(
            candidate_id, reviewer_id=reviewer_id, decision=decision, notes=notes
        )

    def list_calibration_items(self, *, status: str | None = None) -> list[CalibrationAuditItem]:
        return self.downstream.list_calibration_items(status=status)

    async def alist_calibration_items(
        self, *, status: str | None = None
    ) -> list[CalibrationAuditItem]:
        return await self.downstream.alist_calibration_items(status=status)

    def record_human_calibration(
        self,
        audit_id: str,
        human_scores: dict[str, float],
        reviewer_notes: str = "",
        *,
        actor_id: str = "system",
    ) -> CalibrationAuditItem:
        return self.downstream.record_human_calibration(
            audit_id, human_scores, reviewer_notes, actor_id=actor_id
        )

    async def arecord_human_calibration(
        self,
        audit_id: str,
        human_scores: dict[str, float],
        reviewer_notes: str = "",
        *,
        actor_id: str = "system",
    ) -> CalibrationAuditItem:
        return await self.downstream.arecord_human_calibration(
            audit_id, human_scores, reviewer_notes, actor_id=actor_id
        )

    def create_approval(self, record: HITLApprovalRecord) -> str:
        return self.downstream.create_approval(record)

    async def acreate_approval(self, record: HITLApprovalRecord) -> str:
        return await self.downstream.acreate_approval(record)

    def get_approval(self, approval_id: str) -> HITLApprovalRecord | None:
        return self.downstream.get_approval(approval_id)

    async def aget_approval(self, approval_id: str) -> HITLApprovalRecord | None:
        return await self.downstream.aget_approval(approval_id)

    def list_approvals(self, *, status: str | None = None) -> list[HITLApprovalRecord]:
        return self.downstream.list_approvals(status=status)

    async def alist_approvals(self, *, status: str | None = None) -> list[HITLApprovalRecord]:
        return await self.downstream.alist_approvals(status=status)

    def decide_approval(
        self,
        approval_id: str,
        *,
        approver_id: str,
        decision: Literal["approved", "rejected"],
        notes: str = "",
    ) -> HITLApprovalRecord:
        return self.downstream.decide_approval(
            approval_id, approver_id=approver_id, decision=decision, notes=notes
        )

    async def adecide_approval(
        self,
        approval_id: str,
        *,
        approver_id: str,
        decision: Literal["approved", "rejected"],
        notes: str = "",
    ) -> HITLApprovalRecord:
        return await self.downstream.adecide_approval(
            approval_id, approver_id=approver_id, decision=decision, notes=notes
        )

    def mark_approval_executed(
        self, approval_id: str, *, actor_id: str, result: Any
    ) -> HITLApprovalRecord:
        return self.downstream.mark_approval_executed(
            approval_id, actor_id=actor_id, result=result
        )

    async def amark_approval_executed(
        self, approval_id: str, *, actor_id: str, result: Any
    ) -> HITLApprovalRecord:
        return await self.downstream.amark_approval_executed(
            approval_id, actor_id=actor_id, result=result
        )

    def verify_audit_chain(self) -> AuditChainVerification:
        return self.downstream.verify_audit_chain()

    async def averify_audit_chain(self) -> AuditChainVerification:
        return await self.downstream.averify_audit_chain()

    def apply_retention_policy(
        self, policy: RetentionPolicy, *, now: Any | None = None
    ) -> RetentionReport:
        return self.downstream.apply_retention_policy(policy, now=now)

    async def aapply_retention_policy(
        self, policy: RetentionPolicy, *, now: Any | None = None
    ) -> RetentionReport:
        return await self.downstream.aapply_retention_policy(policy, now=now)

    def erase_user_data(
        self, user_id: str, *, actor_id: str, reason: str = "GDPR erasure request"
    ) -> ErasureReport:
        return self.downstream.erase_user_data(user_id, actor_id=actor_id, reason=reason)

    async def aerase_user_data(
        self, user_id: str, *, actor_id: str, reason: str = "GDPR erasure request"
    ) -> ErasureReport:
        return await self.downstream.aerase_user_data(
            user_id, actor_id=actor_id, reason=reason
        )

    def save_aa_calibration(self, record: AACalibrationRecord) -> str:
        return self.downstream.save_aa_calibration(record)

    def get_latest_aa_calibration(
        self,
        *,
        agent_id: str,
        evaluator_digest: str,
        judge_model: str,
    ) -> AACalibrationRecord | None:
        return self.downstream.get_latest_aa_calibration(
            agent_id=agent_id,
            evaluator_digest=evaluator_digest,
            judge_model=judge_model,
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
        return self.downstream.list_traces_page(
            cursor=cursor,
            limit=limit,
            agent_id=agent_id,
            agent_version=agent_version,
            degraded_only=degraded_only,
            verifier_errors_only=verifier_errors_only,
            has_approval_only=has_approval_only,
        )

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
        return await self.downstream.alist_traces_page(
            cursor=cursor,
            limit=limit,
            agent_id=agent_id,
            agent_version=agent_version,
            degraded_only=degraded_only,
            verifier_errors_only=verifier_errors_only,
            has_approval_only=has_approval_only,
        )

    def get_dashboard_counts(self) -> DashboardCounts:
        return self.downstream.get_dashboard_counts()

    async def aget_dashboard_counts(self) -> DashboardCounts:
        return await self.downstream.aget_dashboard_counts()

    def compute_approval_metrics(self) -> ApprovalMetrics:
        return self.downstream.compute_approval_metrics()

    async def acompute_approval_metrics(self) -> ApprovalMetrics:
        return await self.downstream.acompute_approval_metrics()
