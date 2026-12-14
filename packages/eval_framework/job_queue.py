"""Durable JobQueue Backends (PostgreSQL SKIP LOCKED + Zero-Infra SQLite WAL).

Implements Phase 4 Wave C — Items C1, C2, C3 (see docs/ADR_001_JOB_QUEUE.md):
- `PostgresJobQueue`: Production durable queue using PostgreSQL `SELECT ... FOR UPDATE
  SKIP LOCKED`, `UNIQUE (tenant_id, idempotency_key)`, lease expiration recovery,
  exponential backoff retries, and a native Dead-Letter Queue (DLQ).
- `SQLiteJobQueue`: Zero-infra local durable queue sharing identical semantics via WAL
  + `BEGIN IMMEDIATE` atomic claiming.
- Strict No-PII Queue Guard (`validate_id_only_metadata`): Jobs carry trace/run IDs and
  scalar routing metadata ONLY — raw text payloads or PII are rejected at enqueue time.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import threading
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from eval_framework.pii_redactor import PIIRedactor
from eval_framework.schemas import JobRecord, JobStatus, utc_now_iso

FORBIDDEN_QUEUE_KEYS: frozenset[str] = frozenset(
    {
        "task_input",
        "output",
        "prompt",
        "system_prompt",
        "user_prompt",
        "query",
        "answer",
        "trajectory",
        "retrieved_chunks",
        "raw_text",
        "messages",
        "context",
        "bundle",
        "payload",
        "user_email",
        "email",
        "ssn",
        "phone",
        "password",
        "secret",
    }
)

MAX_METADATA_VALUE_CHARS = 512
_PII_CHECKER = PIIRedactor()


def compute_job_idempotency_key(
    *,
    job_type: str,
    ref_id: str,
    verifier_ids: list[str] | tuple[str, ...] | None = None,
    evaluator_digest: str = "",
) -> str:
    """Deterministic SHA-256 idempotency key over (job_type, ref_id, verifier set, evaluator digest)."""
    canonical = json.dumps(
        {
            "job_type": job_type,
            "ref_id": ref_id,
            "verifier_ids": sorted({str(v) for v in (verifier_ids or [])}),
            "evaluator_digest": evaluator_digest,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_id_only_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Enforce Wave C3: job queue metadata carries IDs & routing scalars ONLY (zero PII/payloads)."""
    if not metadata:
        return {}

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                key_lower = str(k).strip().lower()
                if key_lower in FORBIDDEN_QUEUE_KEYS:
                    raise ValueError(
                        f"Queue payload violation at '{path}{k}': raw payload/PII field '{k}' "
                        "is forbidden in job queue metadata. Pass trace_id only."
                    )
                _walk(v, f"{path}{k}.")
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}].")
        elif isinstance(obj, str):
            if len(obj) > MAX_METADATA_VALUE_CHARS:
                raise ValueError(
                    f"Queue payload violation at '{path}': string length {len(obj)} exceeds "
                    f"{MAX_METADATA_VALUE_CHARS} chars; pass references/IDs instead of raw content."
                )
            _, pii_counts = _PII_CHECKER.redact_text(obj)
            if pii_counts:
                raise ValueError(
                    f"PII detected in job queue metadata at '{path}' ({sorted(pii_counts.keys())}); "
                    "queues must carry trace IDs only."
                )

    _walk(metadata, "")
    return dict(metadata)


def _decode_json_dict(val: Any) -> dict[str, Any] | None:
    if val is None:
        return None
    if isinstance(val, dict):
        return val
    return json.loads(str(val))


def _compute_backoff_iso(
    *,
    now: datetime,
    attempts: int,
    base_backoff_seconds: float,
    max_backoff_seconds: float,
) -> str:
    delay = min(max_backoff_seconds, base_backoff_seconds * (2 ** max(0, attempts - 1)))
    return (now + timedelta(seconds=delay)).isoformat()


class DurableJobQueue(ABC):
    """Formal durable JobQueue interface (superset of `contracts.JobQueue`)."""

    @abstractmethod
    async def enqueue(
        self,
        job_type: str,
        ref_id: str,
        metadata: dict[str, Any] | None = None,
        *,
        idempotency_key: str | None = None,
        max_attempts: int = 3,
        checkpoint_path: str | None = None,
    ) -> str:
        """Persist an idempotent, ID-only job. Returns existing job_id on duplicate key."""

    @abstractmethod
    async def claim_next(
        self,
        worker_id: str,
        *,
        lease_seconds: float = 60.0,
        job_types: list[str] | None = None,
        now: datetime | None = None,
    ) -> JobRecord | None:
        """Atomically claim the next ready job or reclaim an expired lease."""

    @abstractmethod
    async def ack(
        self,
        job_id: str,
        *,
        result_summary: dict[str, Any] | None = None,
    ) -> JobRecord:
        """Mark a running job as succeeded."""

    @abstractmethod
    async def fail(
        self,
        job_id: str,
        error: str,
        *,
        base_backoff_seconds: float = 2.0,
        max_backoff_seconds: float = 300.0,
        now: datetime | None = None,
    ) -> JobRecord:
        """Record a job failure: schedule retry with backoff, or move to dead_letter."""

    @abstractmethod
    async def requeue_dead_letter(self, job_id: str) -> JobRecord:
        """Move a dead-letter job back to queued status with attempts reset to 0."""

    @abstractmethod
    async def get_job(self, job_id: str) -> JobRecord | None:
        """Fetch a job by ID."""

    @abstractmethod
    async def list_jobs(
        self,
        *,
        status: JobStatus | None = None,
        job_type: str | None = None,
        limit: int = 100,
    ) -> list[JobRecord]:
        """List jobs filtered by optional status/job_type."""

    async def list_dead_letters(self, *, limit: int = 100) -> list[JobRecord]:
        return await self.list_jobs(status="dead_letter", limit=limit)

    async def drain(self) -> None:
        """No-op for external durable queues (workers drain asynchronously)."""
        return


class SQLiteJobQueue(DurableJobQueue):
    """Zero-infra WAL SQLite durable job queue with atomic leasing & DLQ."""

    def __init__(
        self,
        store_dir: Path | str = ".eval_store",
        *,
        db_name: str = "eval_jobs.db",
        tenant_id: str = "default",
    ) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.store_dir / db_name
        self.tenant_id = tenant_id
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS eval_jobs (
                    tenant_id TEXT NOT NULL DEFAULT 'default',
                    job_id TEXT NOT NULL PRIMARY KEY,
                    job_type TEXT NOT NULL,
                    ref_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    next_run_at TEXT NOT NULL,
                    lease_expires_at TEXT,
                    worker_id TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    checkpoint_path TEXT,
                    result_summary_json TEXT,
                    last_error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE (tenant_id, idempotency_key)
                );
                CREATE INDEX IF NOT EXISTS idx_sq_jobs_claim
                    ON eval_jobs (tenant_id, status, next_run_at ASC);
                CREATE INDEX IF NOT EXISTS idx_sq_jobs_lease
                    ON eval_jobs (tenant_id, status, lease_expires_at ASC);
                """
            )
            conn.commit()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> JobRecord:
        return JobRecord(
            job_id=str(row["job_id"]),
            tenant_id=str(row["tenant_id"]),
            job_type=str(row["job_type"]),
            ref_id=str(row["ref_id"]),
            idempotency_key=str(row["idempotency_key"]),
            status=row["status"],
            attempts=int(row["attempts"]),
            max_attempts=int(row["max_attempts"]),
            next_run_at=str(row["next_run_at"]),
            lease_expires_at=row["lease_expires_at"],
            worker_id=row["worker_id"],
            metadata=_decode_json_dict(row["metadata_json"]) or {},
            checkpoint_path=row["checkpoint_path"],
            result_summary=_decode_json_dict(row["result_summary_json"]),
            last_error=str(row["last_error"] or ""),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def _enqueue_sync(
        self,
        job_type: str,
        ref_id: str,
        metadata: dict[str, Any] | None,
        *,
        idempotency_key: str | None,
        max_attempts: int,
        checkpoint_path: str | None,
    ) -> str:
        clean_meta = validate_id_only_metadata(metadata)
        idem = idempotency_key or compute_job_idempotency_key(
            job_type=job_type,
            ref_id=ref_id,
            verifier_ids=clean_meta.get("verifier_ids"),
            evaluator_digest=str(clean_meta.get("evaluator_digest", "")),
        )
        now_iso = utc_now_iso()
        job_id = f"job-{uuid4().hex[:12]}"
        meta_json = json.dumps(clean_meta, sort_keys=True, separators=(",", ":"), default=str)

        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT job_id FROM eval_jobs WHERE tenant_id = ? AND idempotency_key = ?",
                (self.tenant_id, idem),
            ).fetchone()
            if existing is not None:
                return str(existing["job_id"])
            try:
                conn.execute(
                    """
                    INSERT INTO eval_jobs (
                        tenant_id, job_id, job_type, ref_id, idempotency_key, status,
                        attempts, max_attempts, next_run_at, metadata_json, checkpoint_path,
                        last_error, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'queued', 0, ?, ?, ?, ?, '', ?, ?)
                    """,
                    (
                        self.tenant_id,
                        job_id,
                        job_type,
                        ref_id,
                        idem,
                        max(1, int(max_attempts)),
                        now_iso,
                        meta_json,
                        checkpoint_path,
                        now_iso,
                        now_iso,
                    ),
                )
                conn.commit()
                return job_id
            except sqlite3.IntegrityError:
                existing = conn.execute(
                    "SELECT job_id FROM eval_jobs WHERE tenant_id = ? AND idempotency_key = ?",
                    (self.tenant_id, idem),
                ).fetchone()
                if existing is not None:
                    return str(existing["job_id"])
                raise

    async def enqueue(
        self,
        job_type: str,
        ref_id: str,
        metadata: dict[str, Any] | None = None,
        *,
        idempotency_key: str | None = None,
        max_attempts: int = 3,
        checkpoint_path: str | None = None,
    ) -> str:
        return await asyncio.to_thread(
            self._enqueue_sync,
            job_type,
            ref_id,
            metadata,
            idempotency_key=idempotency_key,
            max_attempts=max_attempts,
            checkpoint_path=checkpoint_path,
        )

    def _claim_next_sync(
        self,
        worker_id: str,
        *,
        lease_seconds: float,
        job_types: list[str] | None,
        now: datetime | None,
    ) -> JobRecord | None:
        ref_now = now or datetime.now(timezone.utc)
        now_iso = ref_now.isoformat()
        lease_iso = (ref_now + timedelta(seconds=lease_seconds)).isoformat()

        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                type_clause = ""
                params: list[Any] = [self.tenant_id, now_iso, now_iso]
                if job_types:
                    placeholders = ",".join("?" for _ in job_types)
                    type_clause = f" AND job_type IN ({placeholders})"
                    params.extend(job_types)
                row = conn.execute(
                    f"""
                    SELECT * FROM eval_jobs
                    WHERE tenant_id = ?
                      AND (
                        (status = 'queued' AND next_run_at <= ?)
                        OR (status = 'running' AND lease_expires_at IS NOT NULL AND lease_expires_at <= ?)
                      )
                      {type_clause}
                    ORDER BY created_at ASC
                    LIMIT 1
                    """,
                    params,
                ).fetchone()
                if row is None:
                    conn.rollback()
                    return None
                new_attempts = int(row["attempts"]) + 1
                conn.execute(
                    """
                    UPDATE eval_jobs
                    SET status = 'running',
                        attempts = ?,
                        worker_id = ?,
                        lease_expires_at = ?,
                        updated_at = ?
                    WHERE tenant_id = ? AND job_id = ?
                    """,
                    (new_attempts, worker_id, lease_iso, now_iso, self.tenant_id, row["job_id"]),
                )
                updated = conn.execute(
                    "SELECT * FROM eval_jobs WHERE tenant_id = ? AND job_id = ?",
                    (self.tenant_id, row["job_id"]),
                ).fetchone()
                conn.commit()
                return self._row_to_record(updated)
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    async def claim_next(
        self,
        worker_id: str,
        *,
        lease_seconds: float = 60.0,
        job_types: list[str] | None = None,
        now: datetime | None = None,
    ) -> JobRecord | None:
        return await asyncio.to_thread(
            self._claim_next_sync,
            worker_id,
            lease_seconds=lease_seconds,
            job_types=job_types,
            now=now,
        )

    def _ack_sync(self, job_id: str, *, result_summary: dict[str, Any] | None) -> JobRecord:
        clean_summary = validate_id_only_metadata(result_summary) if result_summary else None
        now_iso = utc_now_iso()
        summary_json = (
            json.dumps(clean_summary, sort_keys=True, default=str)
            if clean_summary is not None
            else None
        )
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE eval_jobs
                SET status = 'succeeded',
                    lease_expires_at = NULL,
                    result_summary_json = ?,
                    last_error = '',
                    updated_at = ?
                WHERE tenant_id = ? AND job_id = ?
                """,
                (summary_json, now_iso, self.tenant_id, job_id),
            )
            row = conn.execute(
                "SELECT * FROM eval_jobs WHERE tenant_id = ? AND job_id = ?",
                (self.tenant_id, job_id),
            ).fetchone()
            conn.commit()
            if row is None:
                raise KeyError(f"Job not found: {job_id}")
            return self._row_to_record(row)

    async def ack(
        self,
        job_id: str,
        *,
        result_summary: dict[str, Any] | None = None,
    ) -> JobRecord:
        return await asyncio.to_thread(self._ack_sync, job_id, result_summary=result_summary)

    def _fail_sync(
        self,
        job_id: str,
        error: str,
        *,
        base_backoff_seconds: float,
        max_backoff_seconds: float,
        now: datetime | None,
    ) -> JobRecord:
        ref_now = now or datetime.now(timezone.utc)
        now_iso = ref_now.isoformat()
        clean_err, _ = _PII_CHECKER.redact_text(str(error)[:1000])
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT attempts, max_attempts FROM eval_jobs WHERE tenant_id = ? AND job_id = ?",
                (self.tenant_id, job_id),
            ).fetchone()
            if row is None:
                raise KeyError(f"Job not found: {job_id}")
            attempts = int(row["attempts"])
            max_attempts = int(row["max_attempts"])
            if attempts >= max_attempts:
                new_status = "dead_letter"
                next_run_iso = now_iso
            else:
                new_status = "queued"
                next_run_iso = _compute_backoff_iso(
                    now=ref_now,
                    attempts=attempts,
                    base_backoff_seconds=base_backoff_seconds,
                    max_backoff_seconds=max_backoff_seconds,
                )
            conn.execute(
                """
                UPDATE eval_jobs
                SET status = ?,
                    next_run_at = ?,
                    lease_expires_at = NULL,
                    worker_id = NULL,
                    last_error = ?,
                    updated_at = ?
                WHERE tenant_id = ? AND job_id = ?
                """,
                (new_status, next_run_iso, clean_err, now_iso, self.tenant_id, job_id),
            )
            updated = conn.execute(
                "SELECT * FROM eval_jobs WHERE tenant_id = ? AND job_id = ?",
                (self.tenant_id, job_id),
            ).fetchone()
            conn.commit()
            return self._row_to_record(updated)

    async def fail(
        self,
        job_id: str,
        error: str,
        *,
        base_backoff_seconds: float = 2.0,
        max_backoff_seconds: float = 300.0,
        now: datetime | None = None,
    ) -> JobRecord:
        return await asyncio.to_thread(
            self._fail_sync,
            job_id,
            error,
            base_backoff_seconds=base_backoff_seconds,
            max_backoff_seconds=max_backoff_seconds,
            now=now,
        )

    def _requeue_dlq_sync(self, job_id: str) -> JobRecord:
        now_iso = utc_now_iso()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT status FROM eval_jobs WHERE tenant_id = ? AND job_id = ?",
                (self.tenant_id, job_id),
            ).fetchone()
            if row is None:
                raise KeyError(f"Job not found: {job_id}")
            if row["status"] != "dead_letter":
                raise ValueError(f"Job '{job_id}' is in status '{row['status']}', not dead_letter.")
            conn.execute(
                """
                UPDATE eval_jobs
                SET status = 'queued',
                    attempts = 0,
                    next_run_at = ?,
                    lease_expires_at = NULL,
                    worker_id = NULL,
                    updated_at = ?
                WHERE tenant_id = ? AND job_id = ?
                """,
                (now_iso, now_iso, self.tenant_id, job_id),
            )
            updated = conn.execute(
                "SELECT * FROM eval_jobs WHERE tenant_id = ? AND job_id = ?",
                (self.tenant_id, job_id),
            ).fetchone()
            conn.commit()
            return self._row_to_record(updated)

    async def requeue_dead_letter(self, job_id: str) -> JobRecord:
        return await asyncio.to_thread(self._requeue_dlq_sync, job_id)

    def _get_job_sync(self, job_id: str) -> JobRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM eval_jobs WHERE tenant_id = ? AND job_id = ?",
                (self.tenant_id, job_id),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    async def get_job(self, job_id: str) -> JobRecord | None:
        return await asyncio.to_thread(self._get_job_sync, job_id)

    def _list_jobs_sync(
        self,
        *,
        status: JobStatus | None,
        job_type: str | None,
        limit: int,
    ) -> list[JobRecord]:
        clauses = ["tenant_id = ?"]
        params: list[Any] = [self.tenant_id]
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if job_type is not None:
            clauses.append("job_type = ?")
            params.append(job_type)
        params.append(limit)
        where_sql = " AND ".join(clauses)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM eval_jobs WHERE {where_sql} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    async def list_jobs(
        self,
        *,
        status: JobStatus | None = None,
        job_type: str | None = None,
        limit: int = 100,
    ) -> list[JobRecord]:
        return await asyncio.to_thread(
            self._list_jobs_sync, status=status, job_type=job_type, limit=limit
        )


class PostgresJobQueue(DurableJobQueue):
    """Multi-tenant PostgreSQL durable JobQueue using `SELECT ... FOR UPDATE SKIP LOCKED`."""

    def __init__(
        self,
        dsn: str | None = None,
        *,
        tenant_id: str | None = None,
        conn_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.dsn = dsn or os.getenv("EVAL_POSTGRES_DSN", "")
        self.tenant_id = (tenant_id or os.getenv("EVAL_TENANT_ID") or "default").strip()
        self._conn_factory = conn_factory

    @asynccontextmanager
    async def _connection(self) -> AsyncIterator[Any]:
        if self._conn_factory is not None:
            cm = self._conn_factory()
            async with cm as conn:
                yield conn
            return

        if not self.dsn:
            raise ValueError("EVAL_POSTGRES_DSN (or explicit dsn) is required for PostgresJobQueue.")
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
            yield conn

    @staticmethod
    def _row_to_record(row: dict[str, Any]) -> JobRecord:
        return JobRecord(
            job_id=str(row["job_id"]),
            tenant_id=str(row["tenant_id"]),
            job_type=str(row["job_type"]),
            ref_id=str(row["ref_id"]),
            idempotency_key=str(row["idempotency_key"]),
            status=row["status"],
            attempts=int(row["attempts"]),
            max_attempts=int(row["max_attempts"]),
            next_run_at=str(row["next_run_at"]),
            lease_expires_at=str(row["lease_expires_at"]) if row["lease_expires_at"] else None,
            worker_id=row["worker_id"],
            metadata=_decode_json_dict(row["metadata_json"]) or {},
            checkpoint_path=row["checkpoint_path"],
            result_summary=_decode_json_dict(row["result_summary_json"]),
            last_error=str(row["last_error"] or ""),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    async def enqueue(
        self,
        job_type: str,
        ref_id: str,
        metadata: dict[str, Any] | None = None,
        *,
        idempotency_key: str | None = None,
        max_attempts: int = 3,
        checkpoint_path: str | None = None,
    ) -> str:
        clean_meta = validate_id_only_metadata(metadata)
        idem = idempotency_key or compute_job_idempotency_key(
            job_type=job_type,
            ref_id=ref_id,
            verifier_ids=clean_meta.get("verifier_ids"),
            evaluator_digest=str(clean_meta.get("evaluator_digest", "")),
        )
        now_iso = utc_now_iso()
        job_id = f"job-{uuid4().hex[:12]}"
        meta_json = json.dumps(clean_meta, sort_keys=True, separators=(",", ":"), default=str)

        async with self._connection() as conn:
            await conn.execute(
                """
                INSERT INTO eval_jobs (
                    tenant_id, job_id, job_type, ref_id, idempotency_key, status,
                    attempts, max_attempts, next_run_at, metadata_json, checkpoint_path,
                    last_error, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, 'queued', 0, %s, %s, %s::jsonb, %s, '', %s, %s)
                ON CONFLICT (tenant_id, idempotency_key) DO NOTHING
                """,
                (
                    self.tenant_id,
                    job_id,
                    job_type,
                    ref_id,
                    idem,
                    max(1, int(max_attempts)),
                    now_iso,
                    meta_json,
                    checkpoint_path,
                    now_iso,
                    now_iso,
                ),
            )
            cur = await conn.execute(
                "SELECT job_id FROM eval_jobs WHERE tenant_id = %s AND idempotency_key = %s",
                (self.tenant_id, idem),
            )
            row = await cur.fetchone()
            await conn.commit()
            return str(row["job_id"]) if row is not None else job_id

    async def claim_next(
        self,
        worker_id: str,
        *,
        lease_seconds: float = 60.0,
        job_types: list[str] | None = None,
        now: datetime | None = None,
    ) -> JobRecord | None:
        ref_now = now or datetime.now(timezone.utc)
        now_iso = ref_now.isoformat()
        lease_iso = (ref_now + timedelta(seconds=lease_seconds)).isoformat()

        async with self._connection() as conn:
            type_clause = ""
            params: list[Any] = [self.tenant_id, now_iso, now_iso]
            if job_types:
                placeholders = ",".join("%s" for _ in job_types)
                type_clause = f" AND job_type IN ({placeholders})"
                params.extend(job_types)
            cur = await conn.execute(
                f"""
                SELECT * FROM eval_jobs
                WHERE tenant_id = %s
                  AND (
                    (status = 'queued' AND next_run_at <= %s)
                    OR (status = 'running' AND lease_expires_at IS NOT NULL AND lease_expires_at <= %s)
                  )
                  {type_clause}
                ORDER BY created_at ASC
                LIMIT 1
                FOR UPDATE SKIP LOCKED
                """,
                tuple(params),
            )
            row = await cur.fetchone()
            if row is None:
                await conn.commit()
                return None

            new_attempts = int(row["attempts"]) + 1
            await conn.execute(
                """
                UPDATE eval_jobs
                SET status = 'running',
                    attempts = %s,
                    worker_id = %s,
                    lease_expires_at = %s,
                    updated_at = %s
                WHERE tenant_id = %s AND job_id = %s
                """,
                (new_attempts, worker_id, lease_iso, now_iso, self.tenant_id, row["job_id"]),
            )
            cur2 = await conn.execute(
                "SELECT * FROM eval_jobs WHERE tenant_id = %s AND job_id = %s",
                (self.tenant_id, row["job_id"]),
            )
            updated = await cur2.fetchone()
            await conn.commit()
            return self._row_to_record(updated) if updated is not None else None

    async def ack(
        self,
        job_id: str,
        *,
        result_summary: dict[str, Any] | None = None,
    ) -> JobRecord:
        clean_summary = validate_id_only_metadata(result_summary) if result_summary else None
        now_iso = utc_now_iso()
        summary_json = (
            json.dumps(clean_summary, sort_keys=True, default=str)
            if clean_summary is not None
            else None
        )
        async with self._connection() as conn:
            if summary_json is not None:
                await conn.execute(
                    """
                    UPDATE eval_jobs
                    SET status = 'succeeded',
                        lease_expires_at = NULL,
                        result_summary_json = %s::jsonb,
                        last_error = '',
                        updated_at = %s
                    WHERE tenant_id = %s AND job_id = %s
                    """,
                    (summary_json, now_iso, self.tenant_id, job_id),
                )
            else:
                await conn.execute(
                    """
                    UPDATE eval_jobs
                    SET status = 'succeeded',
                        lease_expires_at = NULL,
                        last_error = '',
                        updated_at = %s
                    WHERE tenant_id = %s AND job_id = %s
                    """,
                    (now_iso, self.tenant_id, job_id),
                )
            cur = await conn.execute(
                "SELECT * FROM eval_jobs WHERE tenant_id = %s AND job_id = %s",
                (self.tenant_id, job_id),
            )
            row = await cur.fetchone()
            await conn.commit()
        if row is None:
            raise KeyError(f"Job not found: {job_id}")
        return self._row_to_record(row)

    async def fail(
        self,
        job_id: str,
        error: str,
        *,
        base_backoff_seconds: float = 2.0,
        max_backoff_seconds: float = 300.0,
        now: datetime | None = None,
    ) -> JobRecord:
        ref_now = now or datetime.now(timezone.utc)
        now_iso = ref_now.isoformat()
        clean_err, _ = _PII_CHECKER.redact_text(str(error)[:1000])
        async with self._connection() as conn:
            cur = await conn.execute(
                "SELECT attempts, max_attempts FROM eval_jobs WHERE tenant_id = %s AND job_id = %s",
                (self.tenant_id, job_id),
            )
            row = await cur.fetchone()
            if row is None:
                raise KeyError(f"Job not found: {job_id}")
            attempts = int(row["attempts"])
            max_attempts = int(row["max_attempts"])
            if attempts >= max_attempts:
                new_status = "dead_letter"
                next_run_iso = now_iso
            else:
                new_status = "queued"
                next_run_iso = _compute_backoff_iso(
                    now=ref_now,
                    attempts=attempts,
                    base_backoff_seconds=base_backoff_seconds,
                    max_backoff_seconds=max_backoff_seconds,
                )
            await conn.execute(
                """
                UPDATE eval_jobs
                SET status = %s,
                    next_run_at = %s,
                    lease_expires_at = NULL,
                    worker_id = NULL,
                    last_error = %s,
                    updated_at = %s
                WHERE tenant_id = %s AND job_id = %s
                """,
                (new_status, next_run_iso, clean_err, now_iso, self.tenant_id, job_id),
            )
            cur2 = await conn.execute(
                "SELECT * FROM eval_jobs WHERE tenant_id = %s AND job_id = %s",
                (self.tenant_id, job_id),
            )
            updated = await cur2.fetchone()
            await conn.commit()
        return self._row_to_record(updated)

    async def requeue_dead_letter(self, job_id: str) -> JobRecord:
        now_iso = utc_now_iso()
        async with self._connection() as conn:
            cur = await conn.execute(
                "SELECT status FROM eval_jobs WHERE tenant_id = %s AND job_id = %s",
                (self.tenant_id, job_id),
            )
            row = await cur.fetchone()
            if row is None:
                raise KeyError(f"Job not found: {job_id}")
            if row["status"] != "dead_letter":
                raise ValueError(f"Job '{job_id}' is in status '{row['status']}', not dead_letter.")
            await conn.execute(
                """
                UPDATE eval_jobs
                SET status = 'queued',
                    attempts = 0,
                    next_run_at = %s,
                    lease_expires_at = NULL,
                    worker_id = NULL,
                    updated_at = %s
                WHERE tenant_id = %s AND job_id = %s
                """,
                (now_iso, now_iso, self.tenant_id, job_id),
            )
            cur2 = await conn.execute(
                "SELECT * FROM eval_jobs WHERE tenant_id = %s AND job_id = %s",
                (self.tenant_id, job_id),
            )
            updated = await cur2.fetchone()
            await conn.commit()
        return self._row_to_record(updated)

    async def get_job(self, job_id: str) -> JobRecord | None:
        async with self._connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM eval_jobs WHERE tenant_id = %s AND job_id = %s",
                (self.tenant_id, job_id),
            )
            row = await cur.fetchone()
        return self._row_to_record(row) if row is not None else None

    async def list_jobs(
        self,
        *,
        status: JobStatus | None = None,
        job_type: str | None = None,
        limit: int = 100,
    ) -> list[JobRecord]:
        clauses = ["tenant_id = %s"]
        params: list[Any] = [self.tenant_id]
        if status is not None:
            clauses.append("status = %s")
            params.append(status)
        if job_type is not None:
            clauses.append("job_type = %s")
            params.append(job_type)
        params.append(limit)
        where_sql = " AND ".join(clauses)
        async with self._connection() as conn:
            cur = await conn.execute(
                f"SELECT * FROM eval_jobs WHERE {where_sql} ORDER BY created_at DESC LIMIT %s",
                tuple(params),
            )
            rows = await cur.fetchall()
        return [self._row_to_record(r) for r in rows]


def build_job_queue_from_env(store_dir: Path | str | None = None) -> DurableJobQueue:
    """Build the configured durable JobQueue (zero-infra SQLite default; Postgres via env)."""
    backend = (
        os.getenv("EVAL_JOB_QUEUE_BACKEND")
        or os.getenv("EVAL_STORE_BACKEND", "sqlite")
    ).strip().lower()
    tenant_id = os.getenv("EVAL_TENANT_ID", "default").strip() or "default"
    if backend == "postgres":
        return PostgresJobQueue(
            dsn=os.getenv("EVAL_POSTGRES_DSN", "").strip(),
            tenant_id=tenant_id,
        )
    resolved_dir = (
        Path(store_dir) if store_dir is not None else Path(os.getenv("EVAL_STORE_DIR", ".eval_store"))
    )
    return SQLiteJobQueue(resolved_dir, tenant_id=tenant_id)
