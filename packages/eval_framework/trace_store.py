"""Auditable Trace & Eval Store — Phase 3.5 Wave 3 Hardened.

Hardening Guarantees:
- SQLite WAL mode + 10s busy_timeout + off-event-loop async wrappers (`asave_*`).
- Process-safe file locking (`fcntl.flock` + `threading.Lock`) on JSONL appends.
- Cryptographically hash-chained `audit_events` (`seq`, `prev_hash`, `hash`) with SQLite
  triggers blocking UPDATE and DELETE, plus `verify_audit_chain()` checking DB + JSONL.
- Append-only `trace_revisions` (replaces `INSERT OR REPLACE` on traces so HITL re-saves
  preserve every prior state immutably).
- Redacted judge explanations on save; append-only `calibration_reviews` enforcing exact
  ternary scores `{0.0, 0.5, 1.0}` and item-local verifier IDs (enables double-scoring).
- Reviewed regression-queue promotion (candidates must be reviewed & approved before landing
  in offline datasets).
"""

from __future__ import annotations

import asyncio
import base64
import fcntl
import hashlib
import json
import logging
import random
import sqlite3
import threading
from abc import ABC, abstractmethod
from datetime import datetime, timezone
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

GENESIS_HASH = "0" * 64
ALLOWED_TERNARY_SCORES: frozenset[float] = frozenset({0.0, 0.5, 1.0})


def encode_trace_cursor(timestamp: str, trace_id: str) -> str:
    """Encode a keyset pagination cursor `(timestamp, trace_id)` as URL-safe base64."""
    raw = json.dumps({"ts": timestamp, "tid": trace_id}, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def decode_trace_cursor(cursor: str) -> tuple[str, str]:
    """Decode a keyset pagination cursor back into `(timestamp, trace_id)`."""
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii"))
        data = json.loads(raw.decode("utf-8"))
        return str(data["ts"]), str(data["tid"])
    except Exception as exc:
        raise ValueError(f"Invalid pagination cursor: {cursor!r}") from exc
AUDIT_FORBIDDEN_CONTENT_KEYS: frozenset[str] = frozenset(
    {"task_input", "output", "query", "prompt", "answer", "raw_text"}
)


def compute_payload_digest(canonical_payload_json: str) -> str:
    """SHA-256 digest of a canonical JSON audit payload (enables GDPR erasure without breaking chain)."""
    return hashlib.sha256(canonical_payload_json.encode()).hexdigest()


def sanitize_audit_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Strip raw user content keys from audit metadata; callers rely on payload_digest."""
    sanitized: dict[str, Any] = {}
    for k, v in payload.items():
        if k in AUDIT_FORBIDDEN_CONTENT_KEYS:
            sanitized[f"{k}_digest"] = hashlib.sha256(str(v).encode()).hexdigest()
        else:
            sanitized[k] = v
    return sanitized


def compute_audit_hash(
    *,
    seq: int,
    timestamp: str,
    event_type: str,
    canonical_payload_json: str,
    prev_hash: str,
    payload_digest: str | None = None,
) -> str:
    """Deterministic SHA-256 chain link over an audit event (digest-based in Wave B+)."""
    if payload_digest:
        material = f"{seq}|{timestamp}|{event_type}|{payload_digest}|{prev_hash}"
    else:
        material = f"{seq}|{timestamp}|{event_type}|{canonical_payload_json}|{prev_hash}"
    return hashlib.sha256(material.encode()).hexdigest()


def _append_jsonl_locked(path: Path, line: str, thread_lock: threading.Lock) -> None:
    """Append a single JSONL line safely across threads and processes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with thread_lock, path.open("a", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.write(line + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


class TraceStore(ABC):
    """Repository interface for traces, verifier evaluations, regression & calibration queues."""

    @abstractmethod
    def save_trace(self, bundle: ExecutionBundle, *, redact_pii: bool | None = None) -> str:
        """Persist a new immutable revision of an ExecutionBundle."""

    @abstractmethod
    def get_trace(self, trace_id: str) -> ExecutionBundle | None:
        """Fetch the latest persisted revision of an ExecutionBundle by trace_id."""

    @abstractmethod
    def get_trace_revisions(self, trace_id: str) -> list[ExecutionBundle]:
        """Return all immutable revisions of a trace_id in chronological order."""

    @abstractmethod
    def list_traces(
        self, *, agent_version: str | None = None, limit: int = 100
    ) -> list[ExecutionBundle]:
        """List latest revision of recent persisted ExecutionBundles."""

    @abstractmethod
    def save_evaluation(
        self,
        record: EvaluationRecord,
        *,
        bundle: ExecutionBundle | None = None,
        calibration_sample_rate: float = 0.0,
    ) -> str:
        """Persist a redacted EvaluationRecord and optionally sample into calibration queue."""

    @abstractmethod
    def get_evaluations(self, trace_id: str) -> list[EvaluationRecord]:
        """Return all EvaluationRecords recorded for a trace_id."""

    @abstractmethod
    def enqueue_regression_candidate(self, candidate: RegressionCandidate) -> str:
        """Add an anonymized failure snapshot to the Regression Candidate Queue."""

    @abstractmethod
    def list_regression_candidates(
        self, *, include_promoted: bool = False
    ) -> list[RegressionCandidate]:
        """List captured regression candidates."""

    @abstractmethod
    def review_regression_candidate(
        self,
        candidate_id: str,
        *,
        reviewer_id: str,
        decision: Literal["approved", "rejected"],
        notes: str = "",
    ) -> RegressionCandidate:
        """Record an explicit human review before a regression candidate may be promoted."""

    @abstractmethod
    def list_calibration_items(
        self, *, status: str | None = None
    ) -> list[CalibrationAuditItem]:
        """List sampled evaluations awaiting or completing human calibration."""

    @abstractmethod
    def record_human_calibration(
        self,
        audit_id: str,
        human_scores: dict[str, float],
        reviewer_notes: str = "",
        *,
        actor_id: str = "system",
    ) -> CalibrationAuditItem:
        """Append validated ternary domain-expert scores for judge-to-human agreement analysis."""

    @abstractmethod
    def create_approval(self, record: HITLApprovalRecord) -> str:
        """Persist a pending HITL approval record."""

    @abstractmethod
    def get_approval(self, approval_id: str) -> HITLApprovalRecord | None:
        """Fetch an approval record by approval_id."""

    @abstractmethod
    def list_approvals(self, *, status: str | None = None) -> list[HITLApprovalRecord]:
        """List HITL approval records (optionally filtered by status)."""

    @abstractmethod
    def decide_approval(
        self,
        approval_id: str,
        *,
        approver_id: str,
        decision: Literal["approved", "rejected"],
        notes: str = "",
    ) -> HITLApprovalRecord:
        """Approve or reject a pending HITL request enforcing four-eyes separation."""

    @abstractmethod
    def mark_approval_executed(
        self,
        approval_id: str,
        *,
        actor_id: str,
        result: Any,
    ) -> HITLApprovalRecord:
        """Record exactly-once execution of an approved HITL action."""

    @abstractmethod
    def log_audit_event(self, event_type: str, payload: dict[str, Any]) -> None:
        """Append an immutable hash-chained audit event."""

    @abstractmethod
    def verify_audit_chain(self) -> AuditChainVerification:
        """Cryptographically verify both DB audit_events and audit_trail.jsonl."""

    def apply_retention_policy(
        self, policy: RetentionPolicy, *, now: datetime | None = None
    ) -> RetentionReport:
        """Purge expired operational records per environment without touching audit_events."""
        raise NotImplementedError

    def erase_user_data(
        self,
        user_id: str,
        *,
        actor_id: str,
        reason: str = "GDPR erasure request",
    ) -> ErasureReport:
        """Erase all operational data for `user_id` while keeping hash-chained audit_events intact."""
        raise NotImplementedError

    async def aapply_retention_policy(
        self, policy: RetentionPolicy, *, now: datetime | None = None
    ) -> RetentionReport:
        return await asyncio.to_thread(self.apply_retention_policy, policy, now=now)

    async def aerase_user_data(
        self,
        user_id: str,
        *,
        actor_id: str,
        reason: str = "GDPR erasure request",
    ) -> ErasureReport:
        return await asyncio.to_thread(
            self.erase_user_data, user_id, actor_id=actor_id, reason=reason
        )

    # Full Async TraceStore Interface (Phase 4 Wave A — Item A2)
    async def asave_trace(
        self, bundle: ExecutionBundle, *, redact_pii: bool | None = None
    ) -> str:
        return await asyncio.to_thread(self.save_trace, bundle, redact_pii=redact_pii)

    async def aget_trace(self, trace_id: str) -> ExecutionBundle | None:
        return await asyncio.to_thread(self.get_trace, trace_id)

    async def aget_trace_revisions(self, trace_id: str) -> list[ExecutionBundle]:
        return await asyncio.to_thread(self.get_trace_revisions, trace_id)

    async def alist_traces(
        self, *, agent_version: str | None = None, limit: int = 100
    ) -> list[ExecutionBundle]:
        return await asyncio.to_thread(
            self.list_traces, agent_version=agent_version, limit=limit
        )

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

    async def aget_evaluations(self, trace_id: str) -> list[EvaluationRecord]:
        return await asyncio.to_thread(self.get_evaluations, trace_id)

    async def aenqueue_regression_candidate(self, candidate: RegressionCandidate) -> str:
        return await asyncio.to_thread(self.enqueue_regression_candidate, candidate)

    async def alist_regression_candidates(
        self, *, include_promoted: bool = False
    ) -> list[RegressionCandidate]:
        return await asyncio.to_thread(
            self.list_regression_candidates, include_promoted=include_promoted
        )

    async def areview_regression_candidate(
        self,
        candidate_id: str,
        *,
        reviewer_id: str,
        decision: Literal["approved", "rejected"],
        notes: str = "",
    ) -> RegressionCandidate:
        return await asyncio.to_thread(
            self.review_regression_candidate,
            candidate_id,
            reviewer_id=reviewer_id,
            decision=decision,
            notes=notes,
        )

    async def apromote_regression_candidate_to_jsonl(
        self,
        candidate_id: str,
        target_jsonl: Path | str,
        *,
        actor_id: str = "system",
    ) -> RegressionCandidate:
        return await asyncio.to_thread(
            self.promote_regression_candidate_to_jsonl,
            candidate_id,
            target_jsonl,
            actor_id=actor_id,
        )

    async def alist_calibration_items(
        self, *, status: str | None = None
    ) -> list[CalibrationAuditItem]:
        return await asyncio.to_thread(self.list_calibration_items, status=status)

    async def arecord_human_calibration(
        self,
        audit_id: str,
        human_scores: dict[str, float],
        reviewer_notes: str = "",
        *,
        actor_id: str = "system",
    ) -> CalibrationAuditItem:
        return await asyncio.to_thread(
            self.record_human_calibration,
            audit_id,
            human_scores,
            reviewer_notes,
            actor_id=actor_id,
        )

    async def acreate_approval(self, record: HITLApprovalRecord) -> str:
        return await asyncio.to_thread(self.create_approval, record)

    async def aget_approval(self, approval_id: str) -> HITLApprovalRecord | None:
        return await asyncio.to_thread(self.get_approval, approval_id)

    async def alist_approvals(
        self, *, status: str | None = None
    ) -> list[HITLApprovalRecord]:
        return await asyncio.to_thread(self.list_approvals, status=status)

    async def adecide_approval(
        self,
        approval_id: str,
        *,
        approver_id: str,
        decision: Literal["approved", "rejected"],
        notes: str = "",
    ) -> HITLApprovalRecord:
        return await asyncio.to_thread(
            self.decide_approval,
            approval_id,
            approver_id=approver_id,
            decision=decision,
            notes=notes,
        )

    async def amark_approval_executed(
        self,
        approval_id: str,
        *,
        actor_id: str,
        result: Any,
    ) -> HITLApprovalRecord:
        return await asyncio.to_thread(
            self.mark_approval_executed,
            approval_id,
            actor_id=actor_id,
            result=result,
        )

    async def asave_aa_calibration(self, record: AACalibrationRecord) -> str:
        return await asyncio.to_thread(self.save_aa_calibration, record)

    async def aget_aa_calibration(
        self,
        *,
        agent_id: str,
        evaluator_digest: str,
        judge_model: str,
    ) -> AACalibrationRecord | None:
        return await asyncio.to_thread(
            self.get_aa_calibration,
            agent_id=agent_id,
            evaluator_digest=evaluator_digest,
            judge_model=judge_model,
        )

    async def acompute_judge_human_agreement(self) -> dict[str, dict[str, float]]:
        return await asyncio.to_thread(self.compute_judge_human_agreement)

    async def alog_audit_event(self, event_type: str, payload: dict[str, Any]) -> None:
        await asyncio.to_thread(self.log_audit_event, event_type, payload)

    async def averify_audit_chain(self) -> AuditChainVerification:
        return await asyncio.to_thread(self.verify_audit_chain)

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
        raise NotImplementedError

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
        return await asyncio.to_thread(
            self.list_traces_page,
            cursor=cursor,
            limit=limit,
            agent_id=agent_id,
            agent_version=agent_version,
            degraded_only=degraded_only,
            verifier_errors_only=verifier_errors_only,
            has_approval_only=has_approval_only,
        )

    def get_dashboard_counts(self) -> DashboardCounts:
        raise NotImplementedError

    async def aget_dashboard_counts(self) -> DashboardCounts:
        return await asyncio.to_thread(self.get_dashboard_counts)

    def compute_approval_metrics(self) -> ApprovalMetrics:
        raise NotImplementedError

    async def acompute_approval_metrics(self) -> ApprovalMetrics:
        return await asyncio.to_thread(self.compute_approval_metrics)


class SQLiteTraceStore(TraceStore):
    """Local-first WAL SQLite + hash-chained append-only JSONL Trace & Eval Store."""

    def __init__(
        self,
        store_dir: Path | str = ".eval_store",
        *,
        db_name: str = "eval_platform.db",
        redactor: PIIRedactor | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.store_dir / db_name
        self.audit_log_path = self.store_dir / "audit_trail.jsonl"
        self.redactor = redactor or PIIRedactor()
        self._rng = rng or random.Random()
        self._audit_lock = threading.Lock()
        self._jsonl_lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            # 1. Detect pre-Wave-3 legacy `audit_events` lacking `seq`/`hash` columns
            existing_audit_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(audit_events)").fetchall()
            }
            legacy_audit_renamed = False
            if existing_audit_cols and "hash" not in existing_audit_cols:
                conn.execute("ALTER TABLE audit_events RENAME TO audit_events_legacy_v0")
                legacy_audit_renamed = True
                if self.audit_log_path.exists():
                    archive_path = self.store_dir / "audit_trail.legacy_v0.jsonl"
                    if not archive_path.exists():
                        self.audit_log_path.rename(archive_path)
                    else:
                        self.audit_log_path.unlink()

            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS trace_revisions (
                    trace_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    agent_version TEXT NOT NULL,
                    environment TEXT NOT NULL,
                    task_id TEXT,
                    latency_ms REAL NOT NULL,
                    cost_usd REAL NOT NULL,
                    fallback_triggered INTEGER NOT NULL,
                    hitl_escalated INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (trace_id, revision)
                );
                CREATE INDEX IF NOT EXISTS idx_trace_rev_version ON trace_revisions(agent_version);
                CREATE INDEX IF NOT EXISTS idx_trace_rev_ts ON trace_revisions(timestamp DESC);

                CREATE TRIGGER IF NOT EXISTS trg_trace_revisions_no_update
                BEFORE UPDATE ON trace_revisions
                BEGIN
                    SELECT RAISE(ABORT, 'trace_revisions is append-only; UPDATE forbidden');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_trace_revisions_no_delete
                BEFORE DELETE ON trace_revisions
                BEGIN
                    SELECT RAISE(ABORT, 'trace_revisions is append-only; DELETE forbidden');
                END;

                CREATE TABLE IF NOT EXISTS evaluations (
                    eval_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    agent_version TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    cumulative_reward REAL NOT NULL,
                    passed_all_blocking INTEGER NOT NULL,
                    idempotency_key TEXT,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_evals_trace ON evaluations(trace_id);

                CREATE TABLE IF NOT EXISTS regression_queue (
                    candidate_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    agent_version TEXT NOT NULL,
                    cumulative_reward REAL NOT NULL,
                    trigger_reason TEXT NOT NULL,
                    promoted_to_suite INTEGER NOT NULL DEFAULT 0,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS calibration_queue (
                    audit_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    eval_id TEXT NOT NULL,
                    sampled_at TEXT NOT NULL,
                    agent_version TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS calibration_reviews (
                    review_id TEXT PRIMARY KEY,
                    audit_id TEXT NOT NULL,
                    reviewer_id TEXT NOT NULL,
                    reviewed_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_cal_rev_audit ON calibration_reviews(audit_id);

                CREATE TRIGGER IF NOT EXISTS trg_calibration_reviews_no_update
                BEFORE UPDATE ON calibration_reviews
                BEGIN
                    SELECT RAISE(ABORT, 'calibration_reviews is append-only; UPDATE forbidden');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_calibration_reviews_no_delete
                BEFORE DELETE ON calibration_reviews
                BEGIN
                    SELECT RAISE(ABORT, 'calibration_reviews is append-only; DELETE forbidden');
                END;

                CREATE TABLE IF NOT EXISTS approvals (
                    approval_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    agent_version TEXT NOT NULL,
                    requester_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    decided_at TEXT,
                    decided_by TEXT,
                    executed_at TEXT,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_approvals_status ON approvals(status);

                CREATE TABLE IF NOT EXISTS aa_calibrations (
                    calibration_key TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL,
                    evaluator_digest TEXT NOT NULL,
                    judge_model TEXT NOT NULL,
                    noise_floor REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    payload_digest TEXT,
                    prev_hash TEXT NOT NULL,
                    hash TEXT NOT NULL
                );

                CREATE TRIGGER IF NOT EXISTS trg_audit_events_no_update
                BEFORE UPDATE ON audit_events
                BEGIN
                    SELECT RAISE(ABORT, 'audit_events is append-only; UPDATE forbidden');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_audit_events_no_delete
                BEFORE DELETE ON audit_events
                BEGIN
                    SELECT RAISE(ABORT, 'audit_events is append-only; DELETE forbidden');
                END;
                """
            )

            # 1b. Add `payload_digest` column if upgrading from Wave 3 audit_events table
            post_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(audit_events)").fetchall()
            }
            if "payload_digest" not in post_cols:
                conn.execute("ALTER TABLE audit_events ADD COLUMN payload_digest TEXT")

            # 1c. Add `idempotency_key` column + unique index on evaluations (Wave C2)
            eval_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(evaluations)").fetchall()
            }
            if "idempotency_key" not in eval_cols:
                conn.execute("ALTER TABLE evaluations ADD COLUMN idempotency_key TEXT")
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_evals_idempotency_key "
                "ON evaluations(idempotency_key) WHERE idempotency_key IS NOT NULL"
            )

            # 2. Migrate legacy `audit_events_legacy_v0` forward into hash-chained `audit_events` + JSONL
            if legacy_audit_renamed:
                legacy_rows = conn.execute(
                    "SELECT timestamp, event_type, payload_json FROM audit_events_legacy_v0 ORDER BY id ASC"
                ).fetchall()
                prev_hash = GENESIS_HASH
                jsonl_lines: list[str] = []
                for seq, row in enumerate(legacy_rows, start=1):
                    ts = str(row["timestamp"])
                    ev_type = str(row["event_type"])
                    try:
                        payload_obj = json.loads(str(row["payload_json"]))
                    except json.JSONDecodeError:
                        payload_obj = {"raw": str(row["payload_json"])}
                    canonical_payload = json.dumps(
                        payload_obj, sort_keys=True, separators=(",", ":"), default=str
                    )
                    ev_hash = compute_audit_hash(
                        seq=seq,
                        timestamp=ts,
                        event_type=ev_type,
                        canonical_payload_json=canonical_payload,
                        prev_hash=prev_hash,
                    )
                    conn.execute(
                        """
                        INSERT INTO audit_events (seq, timestamp, event_type, payload_json, prev_hash, hash)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (seq, ts, ev_type, canonical_payload, prev_hash, ev_hash),
                    )
                    jsonl_lines.append(
                        json.dumps(
                            {
                                "seq": seq,
                                "timestamp": ts,
                                "event_type": ev_type,
                                "payload": payload_obj,
                                "prev_hash": prev_hash,
                                "hash": ev_hash,
                            },
                            sort_keys=True,
                            separators=(",", ":"),
                            default=str,
                        )
                    )
                    prev_hash = ev_hash
                if jsonl_lines:
                    self.audit_log_path.write_text(
                        "\n".join(jsonl_lines) + "\n", encoding="utf-8"
                    )

            # 3. Migrate legacy `traces` table into `trace_revisions` (revision=1) if not yet migrated
            has_legacy_traces = (
                conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='traces'"
                ).fetchone()
                is not None
            )
            if has_legacy_traces:
                rev_count = int(
                    conn.execute("SELECT COUNT(*) FROM trace_revisions").fetchone()[0]
                )
                if rev_count == 0:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO trace_revisions (
                            trace_id, revision, timestamp, agent_id, agent_version, environment,
                            task_id, latency_ms, cost_usd, fallback_triggered, hitl_escalated, payload_json
                        )
                        SELECT
                            trace_id, 1, timestamp, agent_id, agent_version, environment,
                            task_id, latency_ms, cost_usd, fallback_triggered, hitl_escalated, payload_json
                        FROM traces
                        """
                    )

    def log_audit_event(self, event_type: str, payload: dict[str, Any]) -> None:
        ts = utc_now_iso()
        clean_payload = sanitize_audit_payload(payload)
        canonical_payload = json.dumps(
            clean_payload, sort_keys=True, separators=(",", ":"), default=str
        )
        p_digest = compute_payload_digest(canonical_payload)

        with self._audit_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                last = conn.execute(
                    "SELECT seq, hash FROM audit_events ORDER BY seq DESC LIMIT 1"
                ).fetchone()
                next_seq = (int(last["seq"]) + 1) if last is not None else 1
                prev_hash = str(last["hash"]) if last is not None else GENESIS_HASH
                event_hash = compute_audit_hash(
                    seq=next_seq,
                    timestamp=ts,
                    event_type=event_type,
                    canonical_payload_json=canonical_payload,
                    prev_hash=prev_hash,
                    payload_digest=p_digest,
                )
                conn.execute(
                    """
                    INSERT INTO audit_events (
                        seq, timestamp, event_type, payload_json, payload_digest, prev_hash, hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (next_seq, ts, event_type, canonical_payload, p_digest, prev_hash, event_hash),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

            record = {
                "seq": next_seq,
                "timestamp": ts,
                "event_type": event_type,
                "payload": json.loads(canonical_payload),
                "payload_digest": p_digest,
                "prev_hash": prev_hash,
                "hash": event_hash,
            }
            _append_jsonl_locked(
                self.audit_log_path,
                json.dumps(record, sort_keys=True, separators=(",", ":"), default=str),
                self._jsonl_lock,
            )

    def list_audit_events(self, limit: int = 50) -> list[dict[str, Any]]:
        """Read the most recent hash-chained audit events in reverse chronological order."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT seq, timestamp, event_type, payload_json, payload_digest, prev_hash, hash "
                "FROM audit_events ORDER BY seq DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "seq": int(r["seq"]),
                "timestamp": r["timestamp"],
                "event_type": r["event_type"],
                "payload": json.loads(r["payload_json"]),
                "payload_digest": r["payload_digest"],
                "prev_hash": r["prev_hash"],
                "hash": r["hash"],
            }
            for r in rows
        ]

    def verify_audit_chain(self) -> AuditChainVerification:
        """Verify cryptographic hash chain integrity in both SQLite and audit_trail.jsonl."""
        errors: list[str] = []
        first_invalid: int | None = None

        with self._connect() as conn:
            db_rows = conn.execute(
                "SELECT seq, timestamp, event_type, payload_json, payload_digest, prev_hash, hash "
                "FROM audit_events ORDER BY seq ASC"
            ).fetchall()

        expected_prev = GENESIS_HASH
        expected_seq = 1
        db_by_seq: dict[int, tuple[str, str, str, str, str]] = {}

        for row in db_rows:
            seq = int(row["seq"])
            ts = str(row["timestamp"])
            ev_type = str(row["event_type"])
            payload_json = str(row["payload_json"])
            p_digest = row["payload_digest"]
            prev_hash = str(row["prev_hash"])
            stored_hash = str(row["hash"])
            db_by_seq[seq] = (ts, ev_type, payload_json, prev_hash, stored_hash)

            if seq != expected_seq:
                errors.append(f"SQLite seq gap/mismatch: expected {expected_seq}, got {seq}.")
                if first_invalid is None:
                    first_invalid = expected_seq
            if prev_hash != expected_prev:
                errors.append(
                    f"SQLite seq={seq} prev_hash mismatch: expected {expected_prev[:12]}, got {prev_hash[:12]}."
                )
                if first_invalid is None:
                    first_invalid = seq
            if p_digest and compute_payload_digest(payload_json) != str(p_digest):
                errors.append(f"SQLite seq={seq} payload_digest mismatch.")
                if first_invalid is None:
                    first_invalid = seq
            recomputed = compute_audit_hash(
                seq=seq,
                timestamp=ts,
                event_type=ev_type,
                canonical_payload_json=payload_json,
                prev_hash=prev_hash,
                payload_digest=str(p_digest) if p_digest else None,
            )
            if stored_hash != recomputed:
                errors.append(
                    f"SQLite seq={seq} hash mismatch: stored {stored_hash[:12]} != computed {recomputed[:12]}."
                )
                if first_invalid is None:
                    first_invalid = seq

            expected_prev = stored_hash
            expected_seq = seq + 1

        jsonl_count = 0
        if self.audit_log_path.exists():
            raw_lines = [
                line
                for line in self.audit_log_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            jsonl_count = len(raw_lines)
            j_prev = GENESIS_HASH
            j_seq = 1
            for idx, line in enumerate(raw_lines, start=1):
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append(f"JSONL line {idx} corrupted JSON: {exc}")
                    if first_invalid is None:
                        first_invalid = idx
                    continue

                seq = int(entry.get("seq", -1))
                ts = str(entry.get("timestamp", ""))
                ev_type = str(entry.get("event_type", ""))
                payload_obj = entry.get("payload", {})
                canonical_payload = json.dumps(
                    payload_obj, sort_keys=True, separators=(",", ":"), default=str
                )
                p_digest = entry.get("payload_digest")
                prev_hash = str(entry.get("prev_hash", ""))
                stored_hash = str(entry.get("hash", ""))

                if seq != j_seq:
                    errors.append(f"JSONL seq mismatch at line {idx}: expected {j_seq}, got {seq}.")
                    if first_invalid is None:
                        first_invalid = j_seq
                if prev_hash != j_prev:
                    errors.append(
                        f"JSONL seq={seq} prev_hash mismatch: expected {j_prev[:12]}, got {prev_hash[:12]}."
                    )
                    if first_invalid is None:
                        first_invalid = seq
                if p_digest and compute_payload_digest(canonical_payload) != str(p_digest):
                    errors.append(f"JSONL seq={seq} payload_digest tampered.")
                    if first_invalid is None:
                        first_invalid = seq
                recomputed = compute_audit_hash(
                    seq=seq,
                    timestamp=ts,
                    event_type=ev_type,
                    canonical_payload_json=canonical_payload,
                    prev_hash=prev_hash,
                    payload_digest=str(p_digest) if p_digest else None,
                )
                if stored_hash != recomputed:
                    errors.append(
                        f"JSONL seq={seq} hash tampered: stored {stored_hash[:12]} != computed {recomputed[:12]}."
                    )
                    if first_invalid is None:
                        first_invalid = seq

                if seq in db_by_seq and db_by_seq[seq][4] != stored_hash:
                    errors.append(f"DB/JSONL hash divergence at seq={seq}.")
                    if first_invalid is None:
                        first_invalid = seq

                j_prev = stored_hash
                j_seq = seq + 1

            if jsonl_count != len(db_rows):
                errors.append(
                    f"DB/JSONL event count mismatch: sqlite={len(db_rows)} vs jsonl={jsonl_count}."
                )
                if first_invalid is None:
                    first_invalid = min(len(db_rows), jsonl_count) + 1
        elif db_rows:
            errors.append(
                f"audit_trail.jsonl missing while SQLite contains {len(db_rows)} audit events."
            )
            first_invalid = 1

        return AuditChainVerification(
            valid=len(errors) == 0,
            db_events=len(db_rows),
            jsonl_events=jsonl_count,
            first_invalid_seq=first_invalid,
            errors=errors,
        )

    def _delete_trace_ids_controlled(self, conn: sqlite3.Connection, trace_ids: list[str]) -> tuple[int, int, int, int]:
        """Controlled purge for retention & GDPR erasure (never touches audit_events)."""
        if not trace_ids:
            return 0, 0, 0, 0
        placeholders = ",".join("?" for _ in trace_ids)
        conn.execute("DROP TRIGGER IF EXISTS trg_trace_revisions_no_delete")
        try:
            t_cur = conn.execute(
                f"DELETE FROM trace_revisions WHERE trace_id IN ({placeholders})", trace_ids
            )
            e_cur = conn.execute(
                f"DELETE FROM evaluations WHERE trace_id IN ({placeholders})", trace_ids
            )
            r_cur = conn.execute(
                f"DELETE FROM regression_queue WHERE trace_id IN ({placeholders})", trace_ids
            )
            c_cur = conn.execute(
                f"DELETE FROM calibration_queue WHERE trace_id IN ({placeholders})", trace_ids
            )
            return t_cur.rowcount, e_cur.rowcount, r_cur.rowcount, c_cur.rowcount
        finally:
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_trace_revisions_no_delete
                BEFORE DELETE ON trace_revisions
                BEGIN
                    SELECT RAISE(ABORT, 'trace_revisions is append-only; DELETE forbidden');
                END;
                """
            )

    def delete_traces(self, trace_ids: list[str]) -> int:
        """Controlled trace purge for retention expiry (never removes audit_events)."""
        if not trace_ids:
            return 0
        with self._connect() as conn:
            t_n, _, _, _ = self._delete_trace_ids_controlled(conn, trace_ids)
            conn.commit()
            return t_n

    def apply_retention_policy(
        self, policy: RetentionPolicy, *, now: datetime | None = None
    ) -> RetentionReport:
        from datetime import timedelta

        ref = now or datetime.now(timezone.utc)
        cutoffs = {
            "production": (ref - timedelta(days=policy.production_days)).isoformat(),
            "offline_eval": (ref - timedelta(days=policy.offline_eval_days)).isoformat(),
            "staging": (ref - timedelta(days=policy.staging_days)).isoformat(),
        }
        with self._connect() as conn:
            expired_ids: list[str] = []
            for env_name, cutoff_iso in cutoffs.items():
                rows = conn.execute(
                    "SELECT DISTINCT trace_id FROM trace_revisions "
                    "WHERE environment = ? AND timestamp < ?",
                    (env_name, cutoff_iso),
                ).fetchall()
                expired_ids.extend(str(r["trace_id"]) for r in rows)
            t_n, e_n, r_n, c_n = self._delete_trace_ids_controlled(conn, sorted(set(expired_ids)))

        report = RetentionReport(
            traces_purged=t_n,
            evaluations_purged=e_n,
            regressions_purged=r_n,
            calibrations_purged=c_n,
        )
        self.log_audit_event(
            "retention_applied",
            {
                "traces_purged": t_n,
                "evaluations_purged": e_n,
                "regressions_purged": r_n,
                "calibrations_purged": c_n,
                "policy": policy.model_dump(mode="json"),
            },
        )
        return report

    def erase_user_data(
        self,
        user_id: str,
        *,
        actor_id: str,
        reason: str = "GDPR erasure request",
    ) -> ErasureReport:
        uid_norm = user_id.strip()
        uid_hash = hashlib.sha256(uid_norm.encode()).hexdigest()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT trace_id, payload_json FROM trace_revisions"
            ).fetchall()
            matching_ids: set[str] = set()
            for r in rows:
                try:
                    data = json.loads(str(r["payload_json"]))
                    if str(data.get("user_context", {}).get("user_id", "")).strip() == uid_norm:
                        matching_ids.add(str(r["trace_id"]))
                except json.JSONDecodeError:
                    continue
            t_n, e_n, r_n, c_n = self._delete_trace_ids_controlled(conn, sorted(matching_ids))

        self.log_audit_event(
            "user_erasure_completed",
            {
                "user_id_hash": uid_hash,
                "actor_id": actor_id,
                "reason": reason,
                "traces_erased": t_n,
                "evaluations_erased": e_n,
                "regressions_erased": r_n,
                "calibrations_erased": c_n,
            },
        )
        chain = self.verify_audit_chain()
        return ErasureReport(
            user_id_hash=uid_hash,
            traces_erased=t_n,
            evaluations_erased=e_n,
            regressions_erased=r_n,
            calibrations_erased=c_n,
            audit_chain_intact=chain.valid,
        )

    def save_trace(self, bundle: ExecutionBundle, *, redact_pii: bool | None = None) -> str:
        should_redact = (bundle.environment == "production") if redact_pii is None else redact_pii
        redaction_counts: dict[str, int] = {}
        to_store = bundle
        if should_redact:
            to_store, redaction_counts = self.redactor.redact_bundle(bundle)

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT COALESCE(MAX(revision), 0) AS max_rev FROM trace_revisions WHERE trace_id = ?",
                (to_store.trace_id,),
            ).fetchone()
            next_rev = int(row["max_rev"]) + 1 if row is not None else 1
            conn.execute(
                """
                INSERT INTO trace_revisions (
                    trace_id, revision, timestamp, agent_id, agent_version, environment,
                    task_id, latency_ms, cost_usd, fallback_triggered, hitl_escalated, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    to_store.trace_id,
                    next_rev,
                    to_store.timestamp,
                    to_store.agent_id,
                    to_store.agent_version,
                    to_store.environment,
                    to_store.task_id,
                    to_store.latency_ms,
                    to_store.cost_usd,
                    int(to_store.fallback_triggered),
                    int(to_store.hitl_escalated),
                    to_store.model_dump_json(),
                ),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

        self.log_audit_event(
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

    def get_trace(self, trace_id: str) -> ExecutionBundle | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM trace_revisions WHERE trace_id = ? "
                "ORDER BY revision DESC LIMIT 1",
                (trace_id,),
            ).fetchone()
        if row is None:
            return None
        return ExecutionBundle.model_validate_json(row["payload_json"])

    def get_trace_revisions(self, trace_id: str) -> list[ExecutionBundle]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM trace_revisions WHERE trace_id = ? "
                "ORDER BY revision ASC",
                (trace_id,),
            ).fetchall()
        return [ExecutionBundle.model_validate_json(r["payload_json"]) for r in rows]

    def list_traces(
        self, *, agent_version: str | None = None, limit: int = 100
    ) -> list[ExecutionBundle]:
        with self._connect() as conn:
            if agent_version:
                rows = conn.execute(
                    """
                    SELECT tr.payload_json
                    FROM trace_revisions tr
                    INNER JOIN (
                        SELECT trace_id, MAX(revision) AS max_rev
                        FROM trace_revisions
                        GROUP BY trace_id
                    ) latest ON tr.trace_id = latest.trace_id AND tr.revision = latest.max_rev
                    WHERE tr.agent_version = ?
                    ORDER BY tr.timestamp DESC LIMIT ?
                    """,
                    (agent_version, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT tr.payload_json
                    FROM trace_revisions tr
                    INNER JOIN (
                        SELECT trace_id, MAX(revision) AS max_rev
                        FROM trace_revisions
                        GROUP BY trace_id
                    ) latest ON tr.trace_id = latest.trace_id AND tr.revision = latest.max_rev
                    ORDER BY tr.timestamp DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [ExecutionBundle.model_validate_json(r["payload_json"]) for r in rows]

    def _redact_evaluation_record(self, record: EvaluationRecord) -> EvaluationRecord:
        """Redact PII from judge explanations before persisting evaluations (Wave 3 Item 12)."""
        redacted_results = []
        for res in record.results:
            clean_exp, _ = self.redactor.redact_text(res.explanation)
            redacted_results.append(res.model_copy(update={"explanation": clean_exp}))
        return record.model_copy(update={"results": redacted_results})

    def save_evaluation(
        self,
        record: EvaluationRecord,
        *,
        bundle: ExecutionBundle | None = None,
        calibration_sample_rate: float = 0.0,
    ) -> str:
        clean_record = self._redact_evaluation_record(record)
        with self._connect() as conn:
            if clean_record.idempotency_key:
                existing = conn.execute(
                    "SELECT eval_id FROM evaluations WHERE idempotency_key = ?",
                    (clean_record.idempotency_key,),
                ).fetchone()
                if existing is not None:
                    return str(existing["eval_id"])
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO evaluations (
                        eval_id, trace_id, timestamp, agent_id, agent_version,
                        stage, cumulative_reward, passed_all_blocking, idempotency_key, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_record.eval_id,
                        clean_record.trace_id,
                        clean_record.timestamp,
                        clean_record.agent_id,
                        clean_record.agent_version,
                        clean_record.stage,
                        clean_record.cumulative_reward,
                        int(clean_record.passed_all_blocking),
                        clean_record.idempotency_key,
                        clean_record.model_dump_json(),
                    ),
                )
            except sqlite3.IntegrityError:
                if clean_record.idempotency_key:
                    existing = conn.execute(
                        "SELECT eval_id FROM evaluations WHERE idempotency_key = ?",
                        (clean_record.idempotency_key,),
                    ).fetchone()
                    if existing is not None:
                        return str(existing["eval_id"])
                raise

        self.log_audit_event(
            "evaluation_saved",
            {
                "eval_id": clean_record.eval_id,
                "trace_id": clean_record.trace_id,
                "stage": clean_record.stage,
                "cumulative_reward": clean_record.cumulative_reward,
                "bundle_digest": clean_record.bundle_digest,
                "evaluator_digest": clean_record.evaluator_digest,
                "judge_models": clean_record.judge_models,
                "judge_prompt_hash": clean_record.judge_prompt_hash,
                "git_sha": clean_record.git_sha,
                "alerts": clean_record.alerts,
            },
        )

        # Governance: Dual-stream production sampling (Wave D1):
        # 1. Capped uniform random stream (unbiased MAE estimation)
        # 2. Stratified stream (near-threshold & verifier-disagreement cases), reported separately
        if bundle is not None and bundle.environment == "production":
            chosen_stream: Literal["uniform", "stratified"] | None = None
            sampling_reason = ""
            if calibration_sample_rate > 0.0 and self._rng.random() < calibration_sample_rate:
                today_prefix = utc_now_iso()[:10]
                with self._connect() as conn:
                    cnt_row = conn.execute(
                        "SELECT COUNT(*) AS cnt FROM calibration_queue WHERE sampled_at LIKE ?",
                        (f"{today_prefix}%",),
                    ).fetchone()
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
                with self._connect() as conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO calibration_queue (
                            audit_id, trace_id, eval_id, sampled_at, agent_version, status, payload_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            item.audit_id,
                            item.trace_id,
                            item.eval_id,
                            item.sampled_at,
                            item.agent_version,
                            item.status,
                            item.model_dump_json(),
                        ),
                    )
                self.log_audit_event(
                    "calibration_sampled",
                    {
                        "audit_id": item.audit_id,
                        "trace_id": clean_record.trace_id,
                        "eval_id": clean_record.eval_id,
                        "sampling_stream": chosen_stream,
                        "sampling_reason": sampling_reason,
                    },
                )

        return clean_record.eval_id

    def get_evaluations(self, trace_id: str) -> list[EvaluationRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM evaluations WHERE trace_id = ? ORDER BY timestamp ASC",
                (trace_id,),
            ).fetchall()
        return [EvaluationRecord.model_validate_json(r["payload_json"]) for r in rows]

    def enqueue_regression_candidate(self, candidate: RegressionCandidate) -> str:
        redacted, counts = self.redactor.redact_candidate(candidate)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO regression_queue (
                    candidate_id, trace_id, created_at, agent_id, agent_version,
                    cumulative_reward, trigger_reason, promoted_to_suite, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    redacted.candidate_id,
                    redacted.trace_id,
                    redacted.created_at,
                    redacted.agent_id,
                    redacted.agent_version,
                    redacted.cumulative_reward,
                    redacted.trigger_reason,
                    int(redacted.promoted_to_suite),
                    redacted.model_dump_json(),
                ),
            )
        self.log_audit_event(
            "regression_candidate_captured",
            {
                "candidate_id": redacted.candidate_id,
                "trace_id": redacted.trace_id,
                "cumulative_reward": redacted.cumulative_reward,
                "trigger_reason": redacted.trigger_reason,
                "failure_tags": redacted.failure_tags,
                "redaction_counts": counts,
            },
        )
        return redacted.candidate_id

    def is_duplicate_query(self, query: str) -> bool:
        """Return True if a normalized query already exists in regression_queue or active candidates."""
        norm = " ".join(query.lower().split())
        if not norm:
            return False
        for cand in self.list_regression_candidates(include_promoted=True):
            if " ".join(cand.task_input.lower().split()) == norm:
                return True
        return False

    def list_regression_candidates(
        self, *, include_promoted: bool = False
    ) -> list[RegressionCandidate]:
        with self._connect() as conn:
            if include_promoted:
                rows = conn.execute(
                    "SELECT payload_json FROM regression_queue ORDER BY created_at DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM regression_queue WHERE promoted_to_suite = 0 "
                    "ORDER BY created_at DESC"
                ).fetchall()
        return [RegressionCandidate.model_validate_json(r["payload_json"]) for r in rows]

    def review_regression_candidate(
        self,
        candidate_id: str,
        *,
        reviewer_id: str,
        decision: Literal["approved", "rejected"],
        notes: str = "",
    ) -> RegressionCandidate:
        """Record an explicit reviewer approval/rejection before dataset promotion (Wave 3.12)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM regression_queue WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Regression candidate not found: {candidate_id}")
            candidate = RegressionCandidate.model_validate_json(row["payload_json"])
            updated = candidate.model_copy(
                update={
                    "review_status": decision,
                    "reviewed_by": reviewer_id,
                    "reviewed_at": utc_now_iso(),
                    "review_notes": notes,
                }
            )
            conn.execute(
                "UPDATE regression_queue SET payload_json = ? WHERE candidate_id = ?",
                (updated.model_dump_json(), candidate_id),
            )
        self.log_audit_event(
            "regression_candidate_reviewed",
            {
                "candidate_id": candidate_id,
                "reviewer_id": reviewer_id,
                "decision": decision,
                "notes": notes,
            },
        )
        return updated

    def promote_regression_candidate_to_jsonl(
        self,
        candidate_id: str,
        target_jsonl: Path | str,
        *,
        actor_id: str = "system",
    ) -> RegressionCandidate:
        """Promote a REVIEWED & APPROVED regression candidate into an offline dataset JSONL."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM regression_queue WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Regression candidate not found: {candidate_id}")
            candidate = RegressionCandidate.model_validate_json(row["payload_json"])
            if candidate.review_status != "approved":
                raise PermissionError(
                    f"Regression candidate '{candidate_id}' has review_status='{candidate.review_status}'. "
                    "Promotion requires explicit human review approval first."
                )
            updated = candidate.model_copy(update={"promoted_to_suite": True})
            conn.execute(
                "UPDATE regression_queue SET promoted_to_suite = 1, payload_json = ? "
                "WHERE candidate_id = ?",
                (updated.model_dump_json(), candidate_id),
            )

        out_path = Path(target_jsonl)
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
        _append_jsonl_locked(out_path, json.dumps(entry), self._jsonl_lock)

        self.log_audit_event(
            "regression_candidate_promoted",
            {
                "candidate_id": candidate_id,
                "target_jsonl": str(out_path),
                "actor_id": actor_id,
                "reviewed_by": updated.reviewed_by,
            },
        )
        return updated

    def list_calibration_items(
        self, *, status: str | None = None
    ) -> list[CalibrationAuditItem]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT payload_json FROM calibration_queue WHERE status = ? "
                    "ORDER BY sampled_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM calibration_queue ORDER BY sampled_at DESC"
                ).fetchall()
        return [CalibrationAuditItem.model_validate_json(r["payload_json"]) for r in rows]

    def record_human_calibration(
        self,
        audit_id: str,
        human_scores: dict[str, float],
        reviewer_notes: str = "",
        *,
        actor_id: str = "system",
    ) -> CalibrationAuditItem:
        """Validate ternary scores + item verifier IDs and APPEND review (enables double-scoring)."""
        if not human_scores:
            raise ValueError("human_scores must include at least one verifier score.")

        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM calibration_queue WHERE audit_id = ?",
                (audit_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Calibration audit item not found: {audit_id}")
            item = CalibrationAuditItem.model_validate_json(row["payload_json"])

            valid_vids = {r.verifier_id for r in item.verifier_results}
            validated_scores: dict[str, float] = {}
            for vid, raw_val in human_scores.items():
                if valid_vids and vid not in valid_vids:
                    raise ValueError(
                        f"Unknown verifier_id '{vid}' for audit item '{audit_id}'. "
                        f"Allowed: {sorted(valid_vids)}"
                    )
                val = float(raw_val)
                if val not in ALLOWED_TERNARY_SCORES:
                    raise ValueError(
                        f"Invalid ternary score {val} for '{vid}'. "
                        "Scores must strictly be one of {0.0, 0.5, 1.0}."
                    )
                validated_scores[vid] = val

            clean_notes, _ = self.redactor.redact_text(reviewer_notes)
            review_entry = CalibrationReviewEntry(
                reviewer_id=actor_id,
                human_scores=validated_scores,
                reviewer_notes=clean_notes,
            )

            # Append into immutable calibration_reviews table (never overwrite prior reviews!)
            conn.execute(
                """
                INSERT INTO calibration_reviews (
                    review_id, audit_id, reviewer_id, reviewed_at, payload_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    review_entry.review_id,
                    audit_id,
                    actor_id,
                    review_entry.reviewed_at,
                    review_entry.model_dump_json(),
                ),
            )

            all_reviews = [*item.reviews, review_entry]
            # Aggregate mean human score across all appended reviews per verifier
            agg_scores: dict[str, list[float]] = {}
            for rev in all_reviews:
                for vid, sc in rev.human_scores.items():
                    agg_scores.setdefault(vid, []).append(sc)
            consensus_scores = {
                vid: round(sum(vals) / len(vals), 4) for vid, vals in agg_scores.items()
            }

            updated = item.model_copy(
                update={
                    "reviews": all_reviews,
                    "human_scores": consensus_scores,
                    "reviewer_notes": clean_notes,
                    "status": "reviewed",
                }
            )
            conn.execute(
                "UPDATE calibration_queue SET status = 'reviewed', payload_json = ? "
                "WHERE audit_id = ?",
                (updated.model_dump_json(), audit_id),
            )

        self.log_audit_event(
            "calibration_reviewed",
            {
                "audit_id": audit_id,
                "review_id": review_entry.review_id,
                "actor_id": actor_id,
                "human_scores": validated_scores,
                "total_reviews": len(all_reviews),
            },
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

        # Wave D1: Material human-vs-judge disagreements (>= 0.5) become proposed dataset items
        # (strictly `pending_review`, requiring human approval before dataset promotion).
        ai_map = {r.verifier_id: float(r.score) for r in item.verifier_results if not r.skipped}
        disagreed = [
            f"{vid}(ai={ai_map[vid]:.2f},human={h_val:.2f})"
            for vid, h_val in validated_scores.items()
            if vid in ai_map and abs(float(h_val) - ai_map[vid]) >= 0.5
        ]
        if disagreed:
            self.enqueue_regression_candidate(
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

    def create_approval(self, record: HITLApprovalRecord) -> str:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO approvals (
                    approval_id, trace_id, agent_id, agent_version, requester_id,
                    tool_name, idempotency_key, status, created_at, decided_at,
                    decided_by, executed_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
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
        self.log_audit_event(
            "hitl_approval_created",
            {
                "approval_id": record.approval_id,
                "trace_id": record.trace_id,
                "requester_id": record.requester_id,
                "tool_name": record.tool_name,
                "idempotency_key": record.idempotency_key,
                "reason_code": record.reason_code,
            },
        )
        return record.approval_id

    def get_approval(self, approval_id: str) -> HITLApprovalRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
        if row is None:
            return None
        return HITLApprovalRecord.model_validate_json(row["payload_json"])

    def list_approvals(self, *, status: str | None = None) -> list[HITLApprovalRecord]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT payload_json FROM approvals WHERE status = ? ORDER BY created_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM approvals ORDER BY created_at DESC"
                ).fetchall()
        return [HITLApprovalRecord.model_validate_json(r["payload_json"]) for r in rows]

    def decide_approval(
        self,
        approval_id: str,
        *,
        approver_id: str,
        decision: Literal["approved", "rejected"],
        notes: str = "",
    ) -> HITLApprovalRecord:
        record = self.get_approval(approval_id)
        if record is None:
            raise KeyError(f"Approval record not found: {approval_id}")

        if record.status != "pending":
            raise ValueError(
                f"Approval '{approval_id}' is already '{record.status}' and cannot be re-decided."
            )

        if record.expires_at:
            exp_dt = datetime.fromisoformat(record.expires_at)
            if exp_dt.tzinfo is None:
                exp_dt = exp_dt.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) > exp_dt:
                expired = record.model_copy(
                    update={"status": "expired", "decided_at": utc_now_iso()}
                )
                with self._connect() as conn:
                    conn.execute(
                        "UPDATE approvals SET status = 'expired', decided_at = ?, payload_json = ? "
                        "WHERE approval_id = ?",
                        (expired.decided_at, expired.model_dump_json(), approval_id),
                    )
                self.log_audit_event(
                    "hitl_approval_expired",
                    {"approval_id": approval_id, "actor_id": approver_id},
                )
                raise ValueError(f"Approval '{approval_id}' has expired.")

        if approver_id.strip().lower() == record.requester_id.strip().lower():
            raise PermissionError(
                f"Four-eyes violation: approver '{approver_id}' cannot decide their own "
                f"approval request '{approval_id}'."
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
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE approvals SET status = ?, decided_at = ?, decided_by = ?, payload_json = ? "
                "WHERE approval_id = ? AND status = 'pending'",
                (decision, now_iso, approver_id, updated.model_dump_json(), approval_id),
            )
            if cur.rowcount == 0:
                raise ValueError(
                    f"Approval '{approval_id}' was already decided concurrently."
                )
        self.log_audit_event(
            f"hitl_approval_{decision}",
            {
                "approval_id": approval_id,
                "actor_id": approver_id,
                "requester_id": record.requester_id,
                "tool_name": record.tool_name,
                "notes": notes,
            },
        )
        return updated

    def mark_approval_executed(
        self,
        approval_id: str,
        *,
        actor_id: str,
        result: Any,
    ) -> HITLApprovalRecord:
        record = self.get_approval(approval_id)
        if record is None:
            raise KeyError(f"Approval record not found: {approval_id}")
        if record.status != "approved":
            raise ValueError(
                f"Cannot execute approval '{approval_id}' with status '{record.status}'."
            )
        if record.executed_at is not None:
            raise ValueError(
                f"Approval '{approval_id}' has already been executed at {record.executed_at}."
            )

        now_iso = utc_now_iso()
        updated = record.model_copy(
            update={"executed_at": now_iso, "execution_result": result}
        )
        with self._connect() as conn:
            conn.execute(
                "UPDATE approvals SET executed_at = ?, payload_json = ? WHERE approval_id = ?",
                (now_iso, updated.model_dump_json(), approval_id),
            )
        self.log_audit_event(
            "hitl_approval_executed",
            {
                "approval_id": approval_id,
                "actor_id": actor_id,
                "tool_name": record.tool_name,
                "idempotency_key": record.idempotency_key,
            },
        )
        return updated

    def save_aa_calibration(self, record: AACalibrationRecord) -> str:
        """Persist measured A/A noise floor for (agent_id, evaluator_digest, judge_model)."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO aa_calibrations (
                    calibration_key, agent_id, evaluator_digest, judge_model,
                    noise_floor, created_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.calibration_key,
                    record.agent_id,
                    record.evaluator_digest,
                    record.judge_model,
                    record.noise_floor,
                    record.created_at,
                    record.model_dump_json(),
                ),
            )
        self.log_audit_event(
            "aa_calibration_recorded",
            {
                "calibration_key": record.calibration_key,
                "agent_id": record.agent_id,
                "evaluator_digest": record.evaluator_digest,
                "judge_model": record.judge_model,
                "noise_floor": record.noise_floor,
            },
        )
        return record.calibration_key

    def get_aa_calibration(
        self,
        *,
        agent_id: str,
        evaluator_digest: str,
        judge_model: str,
    ) -> AACalibrationRecord | None:
        key = f"{agent_id}:{evaluator_digest}:{judge_model}"
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM aa_calibrations WHERE calibration_key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        return AACalibrationRecord.model_validate_json(row["payload_json"])

    def compute_judge_human_agreement(self) -> dict[str, dict[str, float]]:
        """Compute MAE, exact-band agreement, and double-scored inter-rater stats per verifier."""
        reviewed = self.list_calibration_items(status="reviewed")
        deltas: dict[str, list[float]] = {}
        band_matches: dict[str, list[int]] = {}
        inter_rater_agreements: dict[str, list[int]] = {}

        for item in reviewed:
            if not item.human_scores:
                continue
            judge_map = {r.verifier_id: r.score for r in item.verifier_results if not r.skipped}
            for vid, h_score in item.human_scores.items():
                if vid not in judge_map:
                    continue
                diff = abs(judge_map[vid] - h_score)
                deltas.setdefault(vid, []).append(diff)
                band_matches.setdefault(vid, []).append(1 if diff <= 0.25 else 0)

            # Inter-rater agreement when 2+ distinct reviewers double-scored the same item
            if len(item.reviews) >= 2:
                by_reviewer: dict[str, dict[str, float]] = {}
                for rev in item.reviews:
                    by_reviewer[rev.reviewer_id] = rev.human_scores
                reviewers = list(by_reviewer.values())
                if len(reviewers) >= 2:
                    for vid in set(reviewers[0]) & set(reviewers[1]):
                        inter_rater_agreements.setdefault(vid, []).append(
                            1 if reviewers[0][vid] == reviewers[1][vid] else 0
                        )

        summary: dict[str, dict[str, float]] = {}
        for vid, errs in deltas.items():
            entry: dict[str, float] = {
                "samples": float(len(errs)),
                "mae": round(sum(errs) / len(errs), 4),
                "within_0_25_rate": round(sum(band_matches[vid]) / len(errs), 4),
            }
            if vid in inter_rater_agreements:
                ir = inter_rater_agreements[vid]
                entry["double_scored_pairs"] = float(len(ir))
                entry["inter_rater_exact_agreement"] = round(sum(ir) / len(ir), 4)
            summary[vid] = entry
        return summary

    def get_dashboard_counts(self) -> DashboardCounts:
        """Pure SQL COUNT(*) KPIs (zero full-row loading — Wave D5)."""
        with self._connect() as conn:
            traces_cnt = int(
                conn.execute("SELECT COUNT(DISTINCT trace_id) AS c FROM trace_revisions").fetchone()["c"]
            )
            degraded_cnt = int(
                conn.execute(
                    """
                    SELECT COUNT(*) AS c
                    FROM trace_revisions tr
                    INNER JOIN (
                        SELECT trace_id, MAX(revision) AS max_rev
                        FROM trace_revisions GROUP BY trace_id
                    ) latest ON tr.trace_id = latest.trace_id AND tr.revision = latest.max_rev
                    WHERE tr.payload_json NOT LIKE '%"assurance_level":"full"%'
                      AND tr.payload_json NOT LIKE '%"assurance_level": "full"%'
                    """
                ).fetchone()["c"]
            )
            verr_cnt = int(
                conn.execute(
                    """
                    SELECT COUNT(DISTINCT trace_id) AS c FROM evaluations
                    WHERE payload_json LIKE '%"has_verifier_errors":true%'
                       OR payload_json LIKE '%"has_verifier_errors": true%'
                    """
                ).fetchone()["c"]
            )
            pending_reg = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM regression_queue WHERE promoted_to_suite = 0"
                ).fetchone()["c"]
            )
            pending_cal = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM calibration_queue WHERE status = 'pending'"
                ).fetchone()["c"]
            )
            pending_app = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM approvals WHERE status = 'pending'"
                ).fetchone()["c"]
            )
        return DashboardCounts(
            traces_count=traces_cnt,
            degraded_traces_count=degraded_cnt,
            verifier_error_traces_count=verr_cnt,
            pending_regressions=pending_reg,
            pending_calibrations=pending_cal,
            pending_approvals=pending_app,
        )

    def compute_approval_metrics(self) -> ApprovalMetrics:
        """Compute HITL inbox status counts & approval-latency stats (auto-expiring stale rows)."""
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        with self._connect() as conn:
            pending_rows = conn.execute(
                "SELECT approval_id, payload_json FROM approvals WHERE status = 'pending'"
            ).fetchall()
            for prow in pending_rows:
                rec = HITLApprovalRecord.model_validate_json(prow["payload_json"])
                if rec.expires_at and rec.expires_at < now_iso:
                    expired = rec.model_copy(update={"status": "expired"})
                    conn.execute(
                        "UPDATE approvals SET status = 'expired', payload_json = ? WHERE approval_id = ?",
                        (expired.model_dump_json(), rec.approval_id),
                    )
            counts_rows = conn.execute(
                "SELECT status, COUNT(*) AS c FROM approvals GROUP BY status"
            ).fetchall()
            counts = {str(r["status"]): int(r["c"]) for r in counts_rows}
            executed = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM approvals WHERE executed_at IS NOT NULL"
                ).fetchone()["c"]
            )
            decided_rows = conn.execute(
                "SELECT created_at, decided_at FROM approvals WHERE decided_at IS NOT NULL"
            ).fetchall()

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
        """Cursor-paginated trace query with SQL filters & batched eval/approval join (no N+1)."""
        page_limit = max(1, min(200, int(limit)))
        base_cte = """
            WITH latest_traces AS (
                SELECT tr.*
                FROM trace_revisions tr
                INNER JOIN (
                    SELECT trace_id, MAX(revision) AS max_rev
                    FROM trace_revisions
                    GROUP BY trace_id
                ) m ON tr.trace_id = m.trace_id AND tr.revision = m.max_rev
            )
        """
        filter_clauses: list[str] = ["1=1"]
        filter_params: list[Any] = []
        if agent_id:
            filter_clauses.append("lt.agent_id = ?")
            filter_params.append(agent_id)
        if agent_version:
            filter_clauses.append("lt.agent_version = ?")
            filter_params.append(agent_version)
        if degraded_only:
            filter_clauses.append(
                "(lt.payload_json NOT LIKE '%\"assurance_level\":\"full\"%' "
                "AND lt.payload_json NOT LIKE '%\"assurance_level\": \"full\"%')"
            )
        if verifier_errors_only:
            filter_clauses.append(
                "EXISTS (SELECT 1 FROM evaluations ev WHERE ev.trace_id = lt.trace_id "
                "AND (ev.payload_json LIKE '%\"has_verifier_errors\":true%' "
                "OR ev.payload_json LIKE '%\"has_verifier_errors\": true%'))"
            )
        if has_approval_only:
            filter_clauses.append(
                "EXISTS (SELECT 1 FROM approvals ap WHERE ap.trace_id = lt.trace_id)"
            )

        where_base = " AND ".join(filter_clauses)

        cursor_clause = ""
        page_params = list(filter_params)
        if cursor:
            c_ts, c_tid = decode_trace_cursor(cursor)
            cursor_clause = " AND (lt.timestamp < ? OR (lt.timestamp = ? AND lt.trace_id < ?))"
            page_params.extend([c_ts, c_ts, c_tid])
        page_params.append(page_limit + 1)

        with self._connect() as conn:
            total_count = int(
                conn.execute(
                    f"{base_cte} SELECT COUNT(*) AS c FROM latest_traces lt WHERE {where_base}",
                    filter_params,
                ).fetchone()["c"]
            )
            rows = conn.execute(
                f"""
                {base_cte}
                SELECT lt.trace_id, lt.timestamp, lt.payload_json
                FROM latest_traces lt
                WHERE {where_base}{cursor_clause}
                ORDER BY lt.timestamp DESC, lt.trace_id DESC
                LIMIT ?
                """,
                page_params,
            ).fetchall()

            has_more = len(rows) > page_limit
            page_rows = rows[:page_limit]
            trace_ids = [str(r["trace_id"]) for r in page_rows]

            latest_eval_by_tid: dict[str, EvaluationRecord] = {}
            err_tids: set[str] = set()
            approval_counts: dict[str, tuple[int, int]] = {}
            if trace_ids:
                ph = ",".join("?" for _ in trace_ids)
                ev_rows = conn.execute(
                    f"SELECT trace_id, timestamp, payload_json FROM evaluations "
                    f"WHERE trace_id IN ({ph}) ORDER BY timestamp ASC",
                    trace_ids,
                ).fetchall()
                for er in ev_rows:
                    ev = EvaluationRecord.model_validate_json(er["payload_json"])
                    latest_eval_by_tid[ev.trace_id] = ev
                    if ev.has_verifier_errors:
                        err_tids.add(ev.trace_id)

                ap_rows = conn.execute(
                    f"""
                    SELECT trace_id,
                           COUNT(*) AS total_ap,
                           SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) AS pending_ap
                    FROM approvals
                    WHERE trace_id IN ({ph})
                    GROUP BY trace_id
                    """,
                    trace_ids,
                ).fetchall()
                for ar in ap_rows:
                    approval_counts[str(ar["trace_id"])] = (
                        int(ar["pending_ap"] or 0),
                        int(ar["total_ap"] or 0),
                    )

        items: list[TracePageItem] = []
        for r in page_rows:
            bundle = ExecutionBundle.model_validate_json(r["payload_json"])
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
