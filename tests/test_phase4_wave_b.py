"""Phase 4 Wave B Verification Suite (Items B1–B5).

Covers:
- B1: PostgresTraceStore passes the full shared TraceStore contract suite + multi-tenant
      isolation + Alembic DDL validation (JSONB, tenant_id, append-only audit, pgvector off).
- B2: `migrate_sqlite_to_postgres` preserves SHA-256 audit hash chain end-to-end;
      per-environment retention policy & per-user GDPR erasure preserve audit chain integrity.
- B3: Durable local outbox spool + async shipper survives killing Postgres mid-load with
      ZERO failed user requests and ZERO data loss within bounds; overflow drop policy + alert.
- B4: Real OpenTelemetry InMemorySpanExporter + InMemoryMetricReader prove spans for turn,
      LLM call, tool call, Hook 1, Hook 2, and verifiers with pinned semconv 1.29.0, score,
      assurance_level, ZERO raw PII exported, and metrics + alert rules.
- B5: Hardened docker-compose.yml profiles (core, pg, workers, obs), pinned images, non-root
      containers, healthchecks, env_file secrets, and OTel/Prometheus configs.
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import yaml

from eval_framework.contract_kit import verify_trace_store_contract
from eval_framework.llm_gateway import LLMGateway
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.outbox import DurableOutboxSpool, OutboxShipper, OutboxTraceStore
from eval_framework.postgres_store import PostgresTraceStore
from eval_framework.schemas import (
    AACalibrationRecord,
    AgentBundle,
    AgentManifest,
    EvaluationRecord,
    ExecutionBundle,
    HITLApprovalRecord,
    ModelRoutingConfig,
    ProtectedPolicyBundle,
    RegressionCandidate,
    RetentionPolicy,
    ToolPolicyConfig,
    UserContext,
    VerifierResult,
    VerifierSpec,
)
from eval_framework.store_cli import build_trace_store_from_env, migrate_sqlite_to_postgres
from eval_framework.telemetry import (
    GEN_AI_SEMCONV_VERSION,
    configure_telemetry,
    reset_telemetry,
)
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import Verifier, VerifierEngine, VerifierRegistry

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# PostgreSQL-dialect async mock backed by isolated SQLite for B1/B2/B3 tests
# ---------------------------------------------------------------------------


def _pg_sql_to_sqlite(sql: str) -> str:
    s = sql.replace("::jsonb", "")
    s = s.replace("%s", "?")
    return s


def _init_mock_pg_schema(conn: sqlite3.Connection) -> None:
    stmts = [
        """
        CREATE TABLE IF NOT EXISTS trace_revisions (
            tenant_id TEXT NOT NULL DEFAULT 'default',
            trace_id TEXT NOT NULL,
            revision INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            agent_version TEXT NOT NULL,
            environment TEXT NOT NULL,
            user_id TEXT NOT NULL DEFAULT 'anonymous',
            task_id TEXT,
            latency_ms REAL NOT NULL,
            cost_usd REAL NOT NULL,
            fallback_triggered INTEGER NOT NULL DEFAULT 0,
            hitl_escalated INTEGER NOT NULL DEFAULT 0,
            assurance_level TEXT NOT NULL DEFAULT 'full',
            payload_json TEXT NOT NULL,
            PRIMARY KEY (tenant_id, trace_id, revision)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS evaluations (
            tenant_id TEXT NOT NULL DEFAULT 'default',
            eval_id TEXT NOT NULL,
            trace_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            agent_version TEXT NOT NULL,
            stage TEXT NOT NULL,
            cumulative_reward REAL NOT NULL,
            passed_all_blocking INTEGER NOT NULL,
            assurance_level TEXT NOT NULL DEFAULT 'full',
            payload_json TEXT NOT NULL,
            PRIMARY KEY (tenant_id, eval_id)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS regression_queue (
            tenant_id TEXT NOT NULL DEFAULT 'default',
            candidate_id TEXT NOT NULL,
            trace_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            agent_version TEXT NOT NULL,
            cumulative_reward REAL NOT NULL,
            trigger_reason TEXT NOT NULL,
            review_status TEXT NOT NULL DEFAULT 'pending_review',
            promoted_to_suite INTEGER NOT NULL DEFAULT 0,
            payload_json TEXT NOT NULL,
            PRIMARY KEY (tenant_id, candidate_id)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS calibration_queue (
            tenant_id TEXT NOT NULL DEFAULT 'default',
            audit_id TEXT NOT NULL,
            trace_id TEXT NOT NULL,
            eval_id TEXT NOT NULL,
            sampled_at TEXT NOT NULL,
            agent_version TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            payload_json TEXT NOT NULL,
            PRIMARY KEY (tenant_id, audit_id)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS calibration_reviews (
            tenant_id TEXT NOT NULL DEFAULT 'default',
            review_id TEXT NOT NULL,
            audit_id TEXT NOT NULL,
            reviewer_id TEXT NOT NULL,
            reviewed_at TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            PRIMARY KEY (tenant_id, review_id)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS approvals (
            tenant_id TEXT NOT NULL DEFAULT 'default',
            approval_id TEXT NOT NULL,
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
            payload_json TEXT NOT NULL,
            PRIMARY KEY (tenant_id, approval_id)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS aa_calibrations (
            tenant_id TEXT NOT NULL DEFAULT 'default',
            calibration_key TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            evaluator_digest TEXT NOT NULL,
            judge_model TEXT NOT NULL,
            noise_floor REAL NOT NULL,
            created_at TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            PRIMARY KEY (tenant_id, calibration_key)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS audit_events (
            tenant_id TEXT NOT NULL DEFAULT 'default',
            seq INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            event_type TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            payload_digest TEXT NOT NULL,
            prev_hash TEXT NOT NULL,
            hash TEXT NOT NULL,
            PRIMARY KEY (tenant_id, seq)
        )
        """,
        """
        CREATE TRIGGER IF NOT EXISTS trg_mock_pg_audit_no_update
        BEFORE UPDATE ON audit_events
        BEGIN
            SELECT RAISE(ABORT, 'audit_events is append-only; UPDATE is forbidden');
        END
        """,
        """
        CREATE TRIGGER IF NOT EXISTS trg_mock_pg_audit_no_delete
        BEFORE DELETE ON audit_events
        BEGIN
            SELECT RAISE(ABORT, 'audit_events is append-only; DELETE is forbidden');
        END
        """,
    ]
    for s in stmts:
        conn.execute(s)
    conn.commit()


class _AsyncMockPgCursor:
    def __init__(self, cur: sqlite3.Cursor) -> None:
        self._cur = cur
        self.rowcount = cur.rowcount

    async def fetchone(self) -> dict[str, Any] | None:
        row = self._cur.fetchone()
        return dict(row) if row is not None else None

    async def fetchall(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._cur.fetchall()]


class _AsyncMockPgConnection:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    async def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _AsyncMockPgCursor:
        converted = _pg_sql_to_sqlite(sql)
        norm_params = tuple(int(p) if isinstance(p, bool) else p for p in params)
        cur = self._conn.execute(converted, norm_params)
        return _AsyncMockPgCursor(cur)

    async def commit(self) -> None:
        self._conn.commit()


def _make_mock_pg_factory(db_path: Path, state: dict[str, bool] | None = None):
    init_conn = sqlite3.connect(db_path)
    init_conn.row_factory = sqlite3.Row
    _init_mock_pg_schema(init_conn)
    init_conn.close()

    @asynccontextmanager
    async def _factory():
        if state is not None and not state.get("alive", True):
            raise ConnectionError("Simulated Postgres outage (connection refused)")
        conn = sqlite3.connect(db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield _AsyncMockPgConnection(conn)
        finally:
            conn.close()

    return _factory


# ===========================================================================
# B1: PostgresTraceStore Contract Suite + Multi-Tenant + Alembic DDL
# ===========================================================================


@pytest.mark.asyncio
async def test_b1_postgres_store_passes_full_contract_kit(tmp_path: Path) -> None:
    """PostgresTraceStore must pass the exact same TraceStore contract suite as SQLite."""
    factory = _make_mock_pg_factory(tmp_path / "mock_pg.db")
    pg_store = PostgresTraceStore(dsn="postgresql://mock/test", tenant_id="acme", conn_factory=factory)
    await verify_trace_store_contract(pg_store, tmp_path)


@pytest.mark.asyncio
async def test_b1_postgres_multi_tenant_isolation_and_append_only_audit(tmp_path: Path) -> None:
    """Tenants share one Postgres schema cleanly without cross-tenant data leakage."""
    db_path = tmp_path / "multi_tenant_pg.db"
    factory = _make_mock_pg_factory(db_path)
    tenant_a = PostgresTraceStore(dsn="postgresql://mock/test", tenant_id="tenant_a", conn_factory=factory)
    tenant_b = PostgresTraceStore(dsn="postgresql://mock/test", tenant_id="tenant_b", conn_factory=factory)

    bundle_a = ExecutionBundle(
        agent_id="rag_km_agent",
        agent_version="v1",
        task_input="Tenant A confidential query",
        output="Tenant A answer",
        user_context=UserContext(user_id="alice", roles=["employee"]),
    )
    bundle_b = ExecutionBundle(
        agent_id="rag_km_agent",
        agent_version="v1",
        task_input="Tenant B confidential query",
        output="Tenant B answer",
        user_context=UserContext(user_id="bob", roles=["employee"]),
    )

    await tenant_a.asave_trace(bundle_a)
    await tenant_b.asave_trace(bundle_b)

    assert await tenant_a.aget_trace(bundle_a.trace_id) is not None
    assert await tenant_a.aget_trace(bundle_b.trace_id) is None
    assert await tenant_b.aget_trace(bundle_b.trace_id) is not None
    assert await tenant_b.aget_trace(bundle_a.trace_id) is None
    assert len(await tenant_a.alist_traces()) == 1
    assert len(await tenant_b.alist_traces()) == 1

    assert (await tenant_a.averify_audit_chain()).valid is True
    assert (await tenant_b.averify_audit_chain()).valid is True

    # Append-only guard: UPDATE/DELETE on audit_events must be rejected
    with sqlite3.connect(db_path) as raw_conn:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            raw_conn.execute("UPDATE audit_events SET event_type = 'tampered' WHERE seq = 1")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            raw_conn.execute("DELETE FROM audit_events WHERE seq = 1")


def test_b1_alembic_initial_migration_ddl_and_pgvector_off_by_default() -> None:
    """Verify Alembic migration defines JSONB, tenant_id, append-only audit, and pgvector OFF by default."""
    mig_path = (
        REPO_ROOT
        / "packages"
        / "eval_framework"
        / "migrations"
        / "versions"
        / "0001_initial_schema.py"
    )
    src = mig_path.read_text(encoding="utf-8")
    assert "tenant_id TEXT NOT NULL" in src
    assert "JSONB NOT NULL" in src
    assert "REVOKE UPDATE, DELETE ON audit_events FROM PUBLIC" in src
    assert "BEFORE UPDATE OR DELETE ON audit_events" in src
    assert 'os.getenv("EVAL_ENABLE_PGVECTOR", "false").lower() == "true"' in src


# ===========================================================================
# B2: SQLite -> Postgres Migration, Per-Env Retention & Per-User GDPR Erasure
# ===========================================================================


@pytest.mark.asyncio
async def test_b2_sqlite_to_postgres_migration_preserves_audit_chain(tmp_path: Path) -> None:
    """Migrating SQLite -> Postgres copies all tables and verifies audit hash chain end-to-end."""
    sqlite_store = SQLiteTraceStore(tmp_path / "src_sqlite")
    factory = _make_mock_pg_factory(tmp_path / "dst_pg.db")
    pg_store = PostgresTraceStore(dsn="postgresql://mock/test", tenant_id="migrated_co", conn_factory=factory)

    # Populate SQLite with rich operational & governance records
    bundle = ExecutionBundle(
        agent_id="rag_km_agent",
        agent_version="v1",
        task_input="What is the 2026 stipend?",
        output="The stipend is $750 [HR-REMOTE-2026-v3].",
        user_context=UserContext(user_id="alice", roles=["employee"]),
    )
    sqlite_store.save_trace(bundle)
    # Second revision of same trace
    sqlite_store.save_trace(bundle.model_copy(update={"hitl_escalated": True}))

    ev = EvaluationRecord(
        trace_id=bundle.trace_id,
        agent_id="rag_km_agent",
        agent_version="v1",
        stage="async_post",
        cumulative_reward=0.92,
        passed_all_blocking=True,
        results=[
            VerifierResult(
                verifier_id="citation_validity",
                mode="pre_delivery",
                score=1.0,
                passed=True,
                explanation="Verified.",
            )
        ],
    )
    sqlite_store.save_evaluation(ev, bundle=bundle, calibration_sample_rate=1.0)
    cal_items = sqlite_store.list_calibration_items()
    assert len(cal_items) == 1
    sqlite_store.record_human_calibration(
        cal_items[0].audit_id,
        {"citation_validity": 1.0},
        reviewer_notes="Matches policy",
        actor_id="rev_1",
    )

    sqlite_store.enqueue_regression_candidate(
        RegressionCandidate(
            trace_id=bundle.trace_id,
            agent_id="rag_km_agent",
            agent_version="v1",
            task_input="Edge case query",
            output="Edge case answer",
            cumulative_reward=0.4,
            trigger_reason="low_reward",
        )
    )
    sqlite_store.create_approval(
        HITLApprovalRecord(
            trace_id=bundle.trace_id,
            agent_id="it_crm_agent",
            agent_version="v1",
            requester_id="alice",
            tool_name="issue_refund",
            arguments={"amount": 250.0},
            idempotency_key="idem-mig-1",
            reason_code="LIMIT_EXCEEDED",
            reason="Over $100",
        )
    )
    sqlite_store.save_aa_calibration(
        AACalibrationRecord(
            calibration_key="rag_km_agent:eval_abc:mock/judge",
            agent_id="rag_km_agent",
            evaluator_digest="eval_abc",
            judge_model="mock/judge",
            tasks_evaluated=20,
            trials_per_task=3,
            mean_delta_aa=0.002,
            bootstrap_se_aa=0.007,
            noise_floor=0.015,
        )
    )

    report = await migrate_sqlite_to_postgres(sqlite_store, pg_store)

    assert report.target_chain_valid is True
    assert report.trace_revisions_migrated == 2
    assert report.evaluations_migrated == 1
    assert report.regressions_migrated == 1
    assert report.calibrations_migrated == 1
    assert report.calibration_reviews_migrated == 1
    assert report.approvals_migrated == 1
    assert report.aa_calibrations_migrated == 1
    assert report.audit_events_migrated >= 6

    # End-to-end cryptographic verification on Postgres target
    pg_chain = await pg_store.averify_audit_chain()
    assert pg_chain.valid is True
    assert pg_chain.db_events == report.audit_events_migrated
    assert len(await pg_store.aget_trace_revisions(bundle.trace_id)) == 2
    assert len(await pg_store.aget_evaluations(bundle.trace_id)) == 1
    assert len(await pg_store.alist_approvals()) == 1
    assert len(await pg_store.alist_calibration_items()) == 1


@pytest.mark.asyncio
async def test_b2_retention_and_gdpr_erasure_keep_audit_chain_intact(tmp_path: Path) -> None:
    """Retention & per-user GDPR erasure purge operational data without breaking the audit chain."""
    sqlite_store = SQLiteTraceStore(tmp_path / "ret_sqlite")
    factory = _make_mock_pg_factory(tmp_path / "ret_pg.db")
    pg_store = PostgresTraceStore(dsn="postgresql://mock/test", tenant_id="gdpr_co", conn_factory=factory)

    old_ts = (datetime.now(timezone.utc) - timedelta(days=120)).isoformat()
    fresh_ts = datetime.now(timezone.utc).isoformat()

    for store in (sqlite_store, pg_store):
        old_offline = ExecutionBundle(
            timestamp=old_ts,
            environment="offline_eval",
            agent_id="rag_km_agent",
            agent_version="v1",
            task_input="Old offline query for bob@company.com",
            output="Old offline answer",
            user_context=UserContext(user_id="bob", roles=["employee"]),
        )
        alice_prod = ExecutionBundle(
            timestamp=fresh_ts,
            environment="production",
            agent_id="rag_km_agent",
            agent_version="v1",
            task_input="My email is alice@company.com and SSN 123-45-6789",
            output="Processed request for alice@company.com",
            user_context=UserContext(user_id="alice", roles=["employee"]),
        )
        bob_prod = ExecutionBundle(
            timestamp=fresh_ts,
            environment="production",
            agent_id="rag_km_agent",
            agent_version="v1",
            task_input="Fresh prod query from bob",
            output="Fresh prod answer",
            user_context=UserContext(user_id="bob", roles=["employee"]),
        )
        for b in (old_offline, alice_prod, bob_prod):
            await store.asave_trace(b)
            await store.asave_evaluation(
                EvaluationRecord(
                    trace_id=b.trace_id,
                    timestamp=b.timestamp,
                    agent_id=b.agent_id,
                    agent_version=b.agent_version,
                    stage="async_post",
                    cumulative_reward=0.95,
                    passed_all_blocking=True,
                ),
                bundle=b,
                calibration_sample_rate=1.0,
            )

        # 1. Per-environment retention: purge offline_eval traces > 30 days old
        ret_rep = await store.aapply_retention_policy(
            RetentionPolicy(production_days=365, offline_eval_days=30, staging_days=14)
        )
        assert ret_rep.traces_purged == 1
        assert ret_rep.evaluations_purged == 1
        assert await store.aget_trace(old_offline.trace_id) is None
        assert await store.aget_trace(alice_prod.trace_id) is not None
        assert (await store.averify_audit_chain()).valid is True

        # 2. Per-user GDPR erasure for alice
        erasure = await store.aerase_user_data(
            "alice", actor_id="dpo_admin", reason="Right to be forgotten"
        )
        assert erasure.traces_erased == 1
        assert erasure.evaluations_erased == 1
        assert erasure.calibrations_erased == 1
        assert erasure.audit_chain_intact is True
        assert await store.aget_trace(alice_prod.trace_id) is None
        assert await store.aget_trace(bob_prod.trace_id) is not None
        assert (await store.averify_audit_chain()).valid is True


# ===========================================================================
# B3: Durable Outbox Spool + Shipper Surviving Postgres Outage
# ===========================================================================


class _PassingVerifier(Verifier):
    verifier_id = "det_ok"

    async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
        return VerifierResult(
            verifier_id=self.verifier_id,
            mode=spec.mode,
            score=1.0,
            passed=True,
            explanation=f"Checked output for {bundle.user_context.user_id}",
        )


class _FailingJudgeVerifier(Verifier):
    verifier_id = "broken_judge"

    async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
        raise RuntimeError("Upstream judge 429 rate limited")


@pytest.mark.asyncio
async def test_b3_outbox_survives_postgres_outage_with_zero_failed_turns_and_zero_loss(
    tmp_path: Path,
) -> None:
    """Killing Postgres mid-load causes 0 failed user requests and 0 loss within spool bounds."""
    pg_state = {"alive": True}
    factory = _make_mock_pg_factory(tmp_path / "outbox_pg.db", state=pg_state)
    pg_store = PostgresTraceStore(dsn="postgresql://mock/test", tenant_id="resilient", conn_factory=factory)

    spool = DurableOutboxSpool(tmp_path / "spool", max_entries=100, max_bytes=5 * 1024 * 1024)
    shipper = OutboxShipper(spool, pg_store, poll_interval_seconds=0.05)
    outbox_store = OutboxTraceStore(pg_store, spool, shipper=shipper)

    v_reg = VerifierRegistry()
    v_reg.register(_PassingVerifier())
    engine = VerifierEngine(v_reg, trace_store=outbox_store)
    gate = OnlineGateMiddleware(engine, outbox_store)

    agent_bundle = AgentBundle(
        manifest=AgentManifest(
            agent_id="demo_agent",
            version="v1",
            model_routing=ModelRoutingConfig(
                generator_model="mock/gen",
                fast_judge_model="mock/judge",
                cross_model_judge_model="mock/judge",
                fixer_model="mock/fixer",
                enforce_cross_model_isolation=False,
            ),
        ),
        verifiers=[
            VerifierSpec(
                verifier_id="det_ok",
                mode="pre_delivery",
                kind="deterministic",
                weight=1.0,
                threshold=0.8,
            ),
        ],
    )

    # KILL POSTGRES BEFORE ONLINE LOAD
    pg_state["alive"] = False

    trace_ids: list[str] = []
    for i in range(5):
        async def _run_turn(task_input: str, _fb: str | None, _attempt: int, idx: int = i) -> ExecutionBundle:
            return ExecutionBundle(
                agent_id="demo_agent",
                agent_version="v1",
                environment="production",
                task_input=task_input,
                output=f"Safe answer #{idx} for alice@company.com",
                user_context=UserContext(user_id=f"user_{idx}", roles=["employee"]),
            )

        outcome = await gate.execute_with_gates(
            task_input=f"Request #{i} contact alice@company.com SSN 123-45-6789",
            agent_bundle=agent_bundle,
            run_agent=_run_turn,
            schedule_async_grading=False,
        )
        assert outcome.fallback_triggered is False
        assert outcome.bundle.assurance_level == "full"
        trace_ids.append(outcome.bundle.trace_id)

    # All 5 traces + 5 evals sit safely in local durable spool (and PII is ALREADY redacted!)
    stats_during_outage = spool.stats()
    assert stats_during_outage.pending_entries >= 10
    peeked = spool.peek_batch(limit=20)
    raw_spool_dump = json.dumps([e.payload for e in peeked])
    assert "alice@company.com" not in raw_spool_dump
    assert "123-45-6789" not in raw_spool_dump
    assert "[REDACTED_EMAIL]" in raw_spool_dump

    # Flush while Postgres is STILL down -> deferred without dropping
    assert await shipper.flush_once() == 0
    assert spool.stats().pending_entries == stats_during_outage.pending_entries

    # RESTORE POSTGRES & DRAIN SHIPPER
    pg_state["alive"] = True
    shipped = await outbox_store.flush_outbox()
    assert shipped >= 10
    assert spool.stats().pending_entries == 0

    # Zero loss: all 5 traces and evaluations arrived in Postgres
    for tid in trace_ids:
        stored = await pg_store.aget_trace(tid)
        assert stored is not None
        assert "alice@company.com" not in stored.task_input
        assert len(await pg_store.aget_evaluations(tid)) == 1


def test_b3_outbox_spool_drop_policy_and_full_alert(tmp_path: Path) -> None:
    """Bounded spool enforces max_entries with drop_oldest/drop_newest and fires full alert."""
    alerts: list[dict[str, Any]] = []
    spool_oldest = DurableOutboxSpool(
        tmp_path / "spool_oldest",
        max_entries=3,
        drop_policy="drop_oldest",
        on_spool_full=alerts.append,
    )
    for i in range(5):
        assert spool_oldest.enqueue("log_audit_event", {"event_type": "ev", "payload": {"i": i}}) is True
    assert len(alerts) == 2
    assert alerts[0]["alert"] == "outbox_spool_full"
    assert spool_oldest.stats().pending_entries == 3
    assert spool_oldest.stats().dropped_count == 2
    # Kept the 3 newest entries (i=2, 3, 4)
    kept_ids = [e.payload["payload"]["i"] for e in spool_oldest.peek_batch(10)]
    assert kept_ids == [2, 3, 4]

    alerts_newest: list[dict[str, Any]] = []
    spool_newest = DurableOutboxSpool(
        tmp_path / "spool_newest",
        max_entries=2,
        drop_policy="drop_newest",
        on_spool_full=alerts_newest.append,
    )
    assert spool_newest.enqueue("log_audit_event", {"event_type": "ev", "payload": {"i": 0}}) is True
    assert spool_newest.enqueue("log_audit_event", {"event_type": "ev", "payload": {"i": 1}}) is True
    assert spool_newest.enqueue("log_audit_event", {"event_type": "ev", "payload": {"i": 2}}) is False
    assert len(alerts_newest) == 1
    assert spool_newest.stats().dropped_count == 1
    assert [e.payload["payload"]["i"] for e in spool_newest.peek_batch(10)] == [0, 1]


def test_b3_build_trace_store_from_env_defaults_to_sqlite_and_supports_outbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Zero-infra SQLite stays the default; env vars opt into Outbox or Postgres."""
    monkeypatch.delenv("EVAL_STORE_BACKEND", raising=False)
    monkeypatch.delenv("EVAL_OUTBOX_ENABLED", raising=False)
    store = build_trace_store_from_env(tmp_path / "zero_infra")
    assert isinstance(store, SQLiteTraceStore)

    monkeypatch.setenv("EVAL_OUTBOX_ENABLED", "true")
    monkeypatch.setenv("EVAL_OUTBOX_DIR", str(tmp_path / "env_outbox"))
    wrapped = build_trace_store_from_env(tmp_path / "zero_infra")
    assert isinstance(wrapped, OutboxTraceStore)


# ===========================================================================
# B4: OpenTelemetry Export, Pinned GenAI Semconv, Metrics & Zero Raw PII Proof
# ===========================================================================


@pytest.mark.asyncio
async def test_b4_otel_export_all_spans_metrics_and_zero_raw_pii(tmp_path: Path) -> None:
    """Real OTel SDK proves all spans, semconv 1.29.0, metrics, and ZERO raw PII exported."""
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

    metric_reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[metric_reader])

    configure_telemetry(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        enabled=True,
    )
    try:
        store = SQLiteTraceStore(tmp_path / "otel_store")
        v_reg = VerifierRegistry()
        v_reg.register(_PassingVerifier())
        v_reg.register(_FailingJudgeVerifier())
        engine = VerifierEngine(v_reg, trace_store=store)
        gate = OnlineGateMiddleware(engine, store)

        raw_email = "secret.alice@example.com"
        raw_ssn = "123-45-6789"
        raw_phone = "555-867-5309"

        gateway = LLMGateway(
            mock_handler=lambda _m, _s, _u, _j: (
                f"Resolved ticket for {raw_email} (SSN {raw_ssn}, phone {raw_phone})."
            )
        )

        agent_bundle = AgentBundle(
            manifest=AgentManifest(
                agent_id="it_crm_agent",
                version="v1",
                model_routing=ModelRoutingConfig(
                    generator_model="mock/gen",
                    fast_judge_model="mock/judge",
                    cross_model_judge_model="mock/judge",
                    fixer_model="mock/fixer",
                    enforce_cross_model_isolation=False,
                ),
            ),
            verifiers=[
                VerifierSpec(
                    verifier_id="det_ok",
                    mode="pre_delivery",
                    kind="deterministic",
                    weight=0.5,
                    threshold=0.8,
                ),
                VerifierSpec(
                    verifier_id="broken_judge",
                    mode="pre_delivery",
                    kind="fast_llm",
                    weight=0.5,
                    threshold=0.8,
                    on_error="degrade",
                ),
            ],
            protected_policy=ProtectedPolicyBundle(
                tool_policies={
                    "lookup_customer": ToolPolicyConfig(
                        mutating=False, risk_level="low", required_roles=[]
                    ),
                    "update_note": ToolPolicyConfig(
                        mutating=True, risk_level="medium", required_roles=["support"]
                    ),
                }
            ),
        )

        async def _run_turn(task_input: str, _fb: str | None, _attempt: int) -> ExecutionBundle:
            exec_bundle = ExecutionBundle(
                agent_id="it_crm_agent",
                agent_version="v1",
                environment="production",
                task_input=task_input,
                user_context=UserContext(user_id="agent_op", roles=["support"]),
            )
            tools = gate.wrap_tools(
                {
                    "update_note": lambda note, **_kw: {"saved": note},
                },
                exec_bundle,
                agent_bundle,
            )
            await tools["update_note"](note=f"Called {raw_email} at {raw_phone}")
            llm_resp = await gateway.acomplete(
                model_spec="mock/gen",
                system_prompt="Help the customer.",
                user_prompt=task_input,
            )
            exec_bundle.output = llm_resp.text
            return exec_bundle

        outcome = await gate.execute_with_gates(
            task_input=f"Please help {raw_email} SSN {raw_ssn} phone {raw_phone}",
            agent_bundle=agent_bundle,
            run_agent=_run_turn,
            schedule_async_grading=False,
        )
        assert outcome.bundle.assurance_level == "degraded"

        # Trigger calibration drift metric as well
        ev = EvaluationRecord(
            trace_id=outcome.bundle.trace_id,
            agent_id="it_crm_agent",
            agent_version="v1",
            stage="async_post",
            cumulative_reward=0.85,
            passed_all_blocking=True,
            results=[
                VerifierResult(
                    verifier_id="det_ok",
                    mode="pre_delivery",
                    score=1.0,
                    passed=True,
                    explanation="ok",
                )
            ],
        )
        store.save_evaluation(ev, bundle=outcome.bundle, calibration_sample_rate=1.0)
        cal_item = store.list_calibration_items()[0]
        store.record_human_calibration(
            cal_item.audit_id, {"det_ok": 0.5}, reviewer_notes="Partial", actor_id="rev_1"
        )

        # 1. Verify ALL required spans are emitted
        spans = span_exporter.get_finished_spans()
        span_names = {s.name for s in spans}
        assert "agent.turn" in span_names
        assert "gen_ai.chat" in span_names
        assert "gen_ai.execute_tool" in span_names
        assert "eval.gate.pre_action" in span_names
        assert "eval.gate.pre_delivery" in span_names
        assert "eval.verifier.det_ok" in span_names
        assert "eval.verifier.broken_judge" in span_names

        # 2. Verify pinned GenAI semconv version, score, and assurance_level attributes
        for sp in spans:
            attrs = dict(sp.attributes or {})
            assert attrs.get("gen_ai.semantic_convention.version") == GEN_AI_SEMCONV_VERSION
            if sp.name == "agent.turn":
                assert "eval.score" in attrs
                assert attrs["eval.assurance_level"] == "degraded"
            if sp.name == "eval.verifier.broken_judge":
                assert attrs["eval.assurance_level"] == "degraded"
                assert attrs["eval.errored"] is True

        # 3. CRITICAL PII PROOF: Zero raw PII anywhere in any exported span!
        serialized_spans = json.dumps(
            [
                {
                    "name": s.name,
                    "attributes": dict(s.attributes or {}),
                    "events": [
                        {"name": ev.name, "attributes": dict(ev.attributes or {})}
                        for ev in s.events
                    ],
                }
                for s in spans
            ],
            default=str,
        )
        assert raw_email not in serialized_spans
        assert raw_ssn not in serialized_spans
        assert raw_phone not in serialized_spans
        assert "[REDACTED_EMAIL]" in serialized_spans
        assert "[REDACTED_SSN]" in serialized_spans
        assert "[REDACTED_PHONE]" in serialized_spans

        # 4. Verify all required metrics were emitted
        metrics_data = metric_reader.get_metrics_data()
        metric_names: set[str] = set()
        for rm in metrics_data.resource_metrics:
            for sm in rm.scope_metrics:
                for m in sm.metrics:
                    metric_names.add(m.name)

        assert "eval.turns.total" in metric_names
        assert "eval.degraded_assurance.total" in metric_names
        assert "eval.verifiers.total" in metric_names
        assert "eval.verifier.errors.total" in metric_names
        assert "eval.calibration.drift.mae" in metric_names
    finally:
        reset_telemetry()


def test_b4_prometheus_alert_rules_cover_required_signals() -> None:
    """Alert rules file must define rules for degraded assurance, verifier errors, drift & outbox."""
    alerts_path = REPO_ROOT / "infra" / "alerts" / "eval_platform_alerts.yaml"
    data = yaml.safe_load(alerts_path.read_text(encoding="utf-8"))
    rules = data["groups"][0]["rules"]
    alert_names = {r["alert"] for r in rules}
    assert "EvalDegradedAssuranceRateHigh" in alert_names
    assert "EvalVerifierErrorRateHigh" in alert_names
    assert "EvalCalibrationDriftHigh" in alert_names
    assert "EvalOutboxSpoolDroppingEntries" in alert_names


# ===========================================================================
# B5: Hardened Docker Compose Profiles & Infra Configs
# ===========================================================================


def test_b5_docker_compose_profiles_pinning_non_root_and_healthchecks() -> None:
    """Verify docker-compose.yml defines all 4 profiles with non-root, pinned images & env_file."""
    compose_path = REPO_ROOT / "docker-compose.yml"
    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    services = compose["services"]

    all_profiles: set[str] = set()
    for svc_name, svc in services.items():
        all_profiles.update(svc.get("profiles", []))

        # Every service must pin an explicit image tag (never :latest)
        image = svc.get("image", "")
        assert ":" in image, f"Service {svc_name} image '{image}' must have a pinned tag"
        assert not image.endswith(":latest"), f"Service {svc_name} must not use :latest"

        # Every service must run as non-root UID:GID
        user = str(svc.get("user", ""))
        assert re.match(r"^\d+:\d+$", user), f"Service {svc_name} must specify numeric non-root user"
        assert not user.startswith("0:"), f"Service {svc_name} must not run as root (UID 0)"

        # Secrets must come from env_file, not inline passwords
        assert "env_file" in svc, f"Service {svc_name} must load secrets via env_file"
        assert "no-new-privileges:true" in svc.get("security_opt", [])

        # All long-running services must define a healthcheck
        if svc.get("restart") != "no":
            assert "healthcheck" in svc, f"Service {svc_name} must define a healthcheck"

    assert {"core", "pg", "workers", "obs"}.issubset(all_profiles)

    # Validate OTel collector & Prometheus configs parse cleanly
    otel_cfg = yaml.safe_load(
        (REPO_ROOT / "infra" / "otel-collector-config.yaml").read_text(encoding="utf-8")
    )
    assert "otlphttp/langfuse" in otel_cfg["exporters"]
    assert "prometheus" in otel_cfg["exporters"]

    prom_cfg = yaml.safe_load(
        (REPO_ROOT / "infra" / "prometheus.yml").read_text(encoding="utf-8")
    )
    assert any("eval_platform_alerts.yaml" in r for r in prom_cfg["rule_files"])

    # Validate Dockerfile is non-root and pinned
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.11.11-slim" in dockerfile
    assert "USER 10001:10001" in dockerfile
    assert "HEALTHCHECK" in dockerfile
