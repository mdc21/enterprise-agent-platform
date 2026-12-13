"""Auditable Trace & Eval Store with PII Redaction, Regression Queue, and Calibration Sampling.

Local-first SQLite + append-only JSONL audit trail behind a clean TraceStore interface
so PostgreSQL (pgvector + JSONB) can be plugged in later without changing callers.
"""

from __future__ import annotations

import json
import random
import sqlite3
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from eval_framework.pii_redactor import PIIRedactor
from eval_framework.schemas import (
    AACalibrationRecord,
    CalibrationAuditItem,
    EvaluationRecord,
    ExecutionBundle,
    HITLApprovalRecord,
    RegressionCandidate,
    utc_now_iso,
)


class TraceStore(ABC):
    """Repository interface for traces, verifier evaluations, regression & calibration queues."""

    @abstractmethod
    def save_trace(self, bundle: ExecutionBundle, *, redact_pii: bool | None = None) -> str:
        """Persist an ExecutionBundle (redacting PII for production runs by default)."""

    @abstractmethod
    def get_trace(self, trace_id: str) -> ExecutionBundle | None:
        """Fetch a persisted ExecutionBundle by trace_id."""

    @abstractmethod
    def list_traces(self, *, agent_version: str | None = None, limit: int = 100) -> list[ExecutionBundle]:
        """List recent persisted ExecutionBundles."""

    @abstractmethod
    def save_evaluation(
        self,
        record: EvaluationRecord,
        *,
        bundle: ExecutionBundle | None = None,
        calibration_sample_rate: float = 0.0,
    ) -> str:
        """Persist an EvaluationRecord and optionally sample into human calibration queue."""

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
        """Record domain expert scores for judge-to-human agreement analysis."""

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
        """Write an immutable structured audit event."""


class SQLiteTraceStore(TraceStore):
    """Local-first SQLite + append-only JSONL Trace & Eval Store."""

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
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS traces (
                    trace_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    agent_version TEXT NOT NULL,
                    environment TEXT NOT NULL,
                    task_id TEXT,
                    latency_ms REAL NOT NULL,
                    cost_usd REAL NOT NULL,
                    fallback_triggered INTEGER NOT NULL,
                    hitl_escalated INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_traces_version ON traces(agent_version);

                CREATE TABLE IF NOT EXISTS evaluations (
                    eval_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    agent_version TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    cumulative_reward REAL NOT NULL,
                    passed_all_blocking INTEGER NOT NULL,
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
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )

    def log_audit_event(self, event_type: str, payload: dict[str, Any]) -> None:
        ts = utc_now_iso()
        record = {"timestamp": ts, "event_type": event_type, "payload": payload}
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO audit_events (timestamp, event_type, payload_json) VALUES (?, ?, ?)",
                (ts, event_type, json.dumps(payload, default=str)),
            )
        with self.audit_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

    def save_trace(self, bundle: ExecutionBundle, *, redact_pii: bool | None = None) -> str:
        should_redact = (bundle.environment == "production") if redact_pii is None else redact_pii
        redaction_counts: dict[str, int] = {}
        to_store = bundle
        if should_redact:
            to_store, redaction_counts = self.redactor.redact_bundle(bundle)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO traces (
                    trace_id, timestamp, agent_id, agent_version, environment,
                    task_id, latency_ms, cost_usd, fallback_triggered, hitl_escalated, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    to_store.trace_id,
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

        self.log_audit_event(
            "trace_saved",
            {
                "trace_id": to_store.trace_id,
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
                "SELECT payload_json FROM traces WHERE trace_id = ?", (trace_id,)
            ).fetchone()
        if row is None:
            return None
        return ExecutionBundle.model_validate_json(row["payload_json"])

    def list_traces(
        self, *, agent_version: str | None = None, limit: int = 100
    ) -> list[ExecutionBundle]:
        with self._connect() as conn:
            if agent_version:
                rows = conn.execute(
                    "SELECT payload_json FROM traces WHERE agent_version = ? "
                    "ORDER BY timestamp DESC LIMIT ?",
                    (agent_version, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM traces ORDER BY timestamp DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [ExecutionBundle.model_validate_json(r["payload_json"]) for r in rows]

    def save_evaluation(
        self,
        record: EvaluationRecord,
        *,
        bundle: ExecutionBundle | None = None,
        calibration_sample_rate: float = 0.0,
    ) -> str:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO evaluations (
                    eval_id, trace_id, timestamp, agent_id, agent_version,
                    stage, cumulative_reward, passed_all_blocking, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.eval_id,
                    record.trace_id,
                    record.timestamp,
                    record.agent_id,
                    record.agent_version,
                    record.stage,
                    record.cumulative_reward,
                    int(record.passed_all_blocking),
                    record.model_dump_json(),
                ),
            )

        self.log_audit_event(
            "evaluation_saved",
            {
                "eval_id": record.eval_id,
                "trace_id": record.trace_id,
                "stage": record.stage,
                "cumulative_reward": record.cumulative_reward,
                "alerts": record.alerts,
            },
        )

        # Governance: 5-10% production sampling for Human Calibration
        if (
            bundle is not None
            and bundle.environment == "production"
            and calibration_sample_rate > 0.0
            and self._rng.random() < calibration_sample_rate
        ):
            redacted_bundle, _ = self.redactor.redact_bundle(bundle)
            item = CalibrationAuditItem(
                trace_id=record.trace_id,
                eval_id=record.eval_id,
                agent_id=record.agent_id,
                agent_version=record.agent_version,
                task_input=redacted_bundle.task_input,
                output=redacted_bundle.output,
                verifier_results=record.results,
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
                {"audit_id": item.audit_id, "trace_id": record.trace_id, "eval_id": record.eval_id},
            )

        return record.eval_id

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

    def promote_regression_candidate_to_jsonl(
        self,
        candidate_id: str,
        target_jsonl: Path | str,
        *,
        actor_id: str = "system",
    ) -> RegressionCandidate:
        """Promote a redacted regression candidate into an offline dataset JSONL file."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM regression_queue WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Regression candidate not found: {candidate_id}")
            candidate = RegressionCandidate.model_validate_json(row["payload_json"])
            updated = candidate.model_copy(update={"promoted_to_suite": True})
            conn.execute(
                "UPDATE regression_queue SET promoted_to_suite = 1, payload_json = ? "
                "WHERE candidate_id = ?",
                (updated.model_dump_json(), candidate_id),
            )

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
        }
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

        self.log_audit_event(
            "regression_candidate_promoted",
            {
                "candidate_id": candidate_id,
                "target_jsonl": str(out_path),
                "actor_id": actor_id,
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
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM calibration_queue WHERE audit_id = ?",
                (audit_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Calibration audit item not found: {audit_id}")
            item = CalibrationAuditItem.model_validate_json(row["payload_json"])
            updated = item.model_copy(
                update={
                    "human_scores": human_scores,
                    "reviewer_notes": reviewer_notes,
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
            {"audit_id": audit_id, "actor_id": actor_id, "human_scores": human_scores},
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

        # Expiration check
        if record.expires_at:
            exp_dt = datetime.fromisoformat(record.expires_at)
            if exp_dt.tzinfo is None:
                exp_dt = exp_dt.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) > exp_dt:
                expired = record.model_copy(update={"status": "expired", "decided_at": utc_now_iso()})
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

        # Four-eyes separation: requester CANNOT approve their own halted action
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
            conn.execute(
                "UPDATE approvals SET status = ?, decided_at = ?, decided_by = ?, payload_json = ? "
                "WHERE approval_id = ?",
                (decision, now_iso, approver_id, updated.model_dump_json(), approval_id),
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
        """Compute mean absolute error (MAE) and exact-band agreement per verifier."""
        reviewed = self.list_calibration_items(status="reviewed")
        deltas: dict[str, list[float]] = {}
        band_matches: dict[str, list[int]] = {}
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

        summary: dict[str, dict[str, float]] = {}
        for vid, errs in deltas.items():
            summary[vid] = {
                "samples": float(len(errs)),
                "mae": round(sum(errs) / len(errs), 4),
                "within_0_25_rate": round(sum(band_matches[vid]) / len(errs), 4),
            }
        return summary
