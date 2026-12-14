"""Phase 4 Wave C Verification Suite (Items C1–C4).

Covers:
- C1: ADR-001 exists; BOTH SQLiteJobQueue and PostgresJobQueue pass the shared
      `verify_durable_job_queue_contract()` kit; Alembic migration 0002 DDL validated.
- C2: Killing a worker mid-run produces ZERO duplicate evaluations (DB-enforced
      `idempotency_key`), benchmark/fixer jobs resume from per-trial checkpoints without
      re-running completed trials, retry/backoff/DLQ + Job Status API enforce RBAC.
- C3: Queue inspection proves ZERO raw PII / payload content in `eval_jobs`; workers
      grade already-redacted traces from TraceStore; redaction impact study runs cleanly.
- C4: Shared provider/model `TokenBucketRateLimiter` + `JudgeConcurrencyLimiter` turn
      a 429 burst into smooth throughput throttling with ZERO verifier errors and
      strictly bounded judge concurrency.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from eval_framework.adapters.base import EnvironmentAdapter
from eval_framework.auth import TokenVerifier, issue_hs256_token
from eval_framework.contract_kit import verify_durable_job_queue_contract
from eval_framework.fixer_loop import VarianceBenchmarkRunner
from eval_framework.job_queue import (
    PostgresJobQueue,
    SQLiteJobQueue,
)
from eval_framework.llm_gateway import LLMGateway, RetryableProviderError
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.rate_limiter import JudgeConcurrencyLimiter, TokenBucketRateLimiter
from eval_framework.schemas import (
    AgentBundle,
    AgentManifest,
    BenchmarkTask,
    ExecutionBundle,
    ModelRoutingConfig,
    UserContext,
    VerifierResult,
    VerifierSpec,
)
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import Verifier, VerifierEngine, VerifierRegistry
from eval_framework.worker import (
    DurableWorker,
    enqueue_benchmark_job,
    enqueue_fixer_job,
    make_stage2_grade_handler,
)
from interface.api import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_JWT_SECRET = "wave-c-test-secret-key-32-bytes-minimum!!"


# ---------------------------------------------------------------------------
# PostgreSQL-dialect async mock for PostgresJobQueue (translates SKIP LOCKED)
# ---------------------------------------------------------------------------


def _pg_jobs_sql_to_sqlite(sql: str) -> str:
    s = sql.replace("::jsonb", "")
    s = s.replace("FOR UPDATE SKIP LOCKED", "")
    s = s.replace("%s", "?")
    return s


class _MockPgCursor:
    def __init__(self, cur: sqlite3.Cursor) -> None:
        self._cur = cur
        self.rowcount = cur.rowcount

    async def fetchone(self) -> dict[str, Any] | None:
        row = self._cur.fetchone()
        return dict(row) if row is not None else None

    async def fetchall(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._cur.fetchall()]


class _MockPgConn:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    async def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _MockPgCursor:
        converted = _pg_jobs_sql_to_sqlite(sql)
        norm = tuple(int(p) if isinstance(p, bool) else p for p in params)
        cur = self._conn.execute(converted, norm)
        return _MockPgCursor(cur)

    async def commit(self) -> None:
        self._conn.commit()


def _make_mock_pg_jobs_factory(db_path: Path):
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS eval_jobs (
            tenant_id TEXT NOT NULL DEFAULT 'default',
            job_id TEXT NOT NULL,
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
            PRIMARY KEY (tenant_id, job_id),
            UNIQUE (tenant_id, idempotency_key)
        );
        """
    )
    conn.commit()
    conn.close()

    @asynccontextmanager
    async def _factory():
        c = sqlite3.connect(db_path, timeout=15.0)
        c.row_factory = sqlite3.Row
        try:
            yield _MockPgConn(c)
        finally:
            c.close()

    return _factory


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_demo_bundle() -> AgentBundle:
    return AgentBundle(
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
            calibration_sample_rate=0.0,
        ),
        verifiers=[
            VerifierSpec(
                verifier_id="det_pre",
                mode="pre_delivery",
                kind="deterministic",
                weight=0.5,
                threshold=0.8,
            ),
            VerifierSpec(
                verifier_id="async_judge",
                mode="async_post",
                kind="cross_model_llm",
                weight=0.5,
                threshold=0.8,
            ),
        ],
    )


class _SimpleVerifier(Verifier):
    def __init__(self, vid: str, score: float = 1.0) -> None:
        self.verifier_id = vid
        self._score = score

    async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
        return VerifierResult(
            verifier_id=self.verifier_id,
            mode=spec.mode,
            score=self._score,
            passed=self._score >= spec.threshold,
            explanation=f"Scored trace {bundle.trace_id}",
        )


# ===========================================================================
# C1: ADR + Shared DurableJobQueue Contract (SQLite & Postgres)
# ===========================================================================


@pytest.mark.asyncio
async def test_c1_adr_migration_and_both_job_queues_pass_contract(tmp_path: Path) -> None:
    """ADR-001 exists, Alembic 0002 DDL is valid, and both SQLite & Postgres queues pass contract."""
    adr_path = REPO_ROOT / "docs" / "ADR_001_JOB_QUEUE.md"
    adr_text = adr_path.read_text(encoding="utf-8")
    assert "PostgreSQL" in adr_text
    assert "Redis" in adr_text and "ARQ" in adr_text
    assert "SKIP LOCKED" in adr_text

    mig_path = (
        REPO_ROOT
        / "packages"
        / "eval_framework"
        / "migrations"
        / "versions"
        / "0002_durable_jobs.py"
    )
    mig_src = mig_path.read_text(encoding="utf-8")
    assert "CREATE TABLE IF NOT EXISTS eval_jobs" in mig_src
    assert "UNIQUE (tenant_id, idempotency_key)" in mig_src
    assert "uq_pg_evals_tenant_idem" in mig_src

    sqlite_q = SQLiteJobQueue(tmp_path / "sq_jobs", tenant_id="acme")
    await verify_durable_job_queue_contract(sqlite_q)

    pg_factory = _make_mock_pg_jobs_factory(tmp_path / "pg_jobs.db")
    pg_q = PostgresJobQueue(dsn="postgresql://mock/test", tenant_id="acme", conn_factory=pg_factory)
    await verify_durable_job_queue_contract(pg_q)


# ===========================================================================
# C2 + C3: Crash-Safe Idempotent Stage 2 Worker, No PII in Queue, Resumable Benchmarks & API
# ===========================================================================


@pytest.mark.asyncio
async def test_c2_c3_worker_kill_mid_run_produces_no_duplicate_evals_and_zero_pii_in_queue(
    tmp_path: Path,
) -> None:
    """Killing a Stage 2 worker after saving eval but before ack yields 0 duplicate evals & 0 PII in queue."""
    store = SQLiteTraceStore(tmp_path / "store")
    queue = SQLiteJobQueue(tmp_path / "store")
    bundle_cfg = _make_demo_bundle()

    observed_worker_inputs: list[str] = []

    class _RecordingAsyncVerifier(Verifier):
        verifier_id = "async_judge"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            observed_worker_inputs.append(bundle.task_input)
            return VerifierResult(
                verifier_id=self.verifier_id,
                mode=spec.mode,
                score=0.95,
                passed=True,
                explanation="Async post check passed.",
            )

    def _build_engine(_ab: AgentBundle) -> VerifierEngine:
        reg = VerifierRegistry()
        reg.register(_SimpleVerifier("det_pre", 1.0))
        reg.register(_RecordingAsyncVerifier())
        return VerifierEngine(reg, trace_store=store)

    gate = OnlineGateMiddleware(_build_engine(bundle_cfg), store, job_queue=queue)

    raw_email = "secret.user@corp.com"
    raw_ssn = "123-45-6789"

    async def _run_turn(task_input: str, _fb: str | None, _attempt: int) -> ExecutionBundle:
        return ExecutionBundle(
            agent_id="demo_agent",
            agent_version="v1",
            environment="production",
            task_input=task_input,
            output="Your $750 stipend is active.",
            user_context=UserContext(user_id="u_alice", roles=["employee"]),
        )

    outcome = await gate.execute_with_gates(
        task_input=f"Hi I am {raw_email}, SSN {raw_ssn}, what is my stipend?",
        agent_bundle=bundle_cfg,
        run_agent=_run_turn,
        schedule_async_grading=True,
    )
    trace_id = outcome.bundle.trace_id

    # C3 INSPECTION: Inspect raw SQLite `eval_jobs` rows directly — ZERO PII / payload content!
    with sqlite3.connect(queue.db_path) as raw_conn:
        rows = [dict(zip([c[0] for c in raw_conn.execute("SELECT * FROM eval_jobs").description], r)) for r in raw_conn.execute("SELECT * FROM eval_jobs").fetchall()]
    assert len(rows) == 1
    raw_queue_dump = json.dumps(rows)
    assert trace_id in raw_queue_dump
    assert raw_email not in raw_queue_dump
    assert raw_ssn not in raw_queue_dump
    assert "stipend" not in raw_queue_dump
    assert "task_input" not in raw_queue_dump

    # C2 CRASH SIMULATION: Worker 1 claims job, runs handler (saving eval), then DIES before ack!
    t0 = datetime(2026, 12, 14, 1, 0, 0, tzinfo=timezone.utc)
    stage2_handler = make_stage2_grade_handler(
        trace_store=store,
        resolve_agent_bundle=lambda _aid, _ver: bundle_cfg,
        build_verifier_engine=_build_engine,
    )

    claimed_by_w1 = await queue.claim_next("worker-1", lease_seconds=30.0, now=t0)
    assert claimed_by_w1 is not None
    await stage2_handler(claimed_by_w1)
    # Worker 1 crashes here WITHOUT calling queue.ack()!

    # Worker 2 reclaims the job after lease expiration and completes cleanly
    worker_2 = DurableWorker(queue, worker_id="worker-2", lease_seconds=30.0)
    worker_2.register_handler("stage2_grade", stage2_handler)
    done_job = await worker_2.process_one(now=t0 + timedelta(seconds=45))
    assert done_job is not None and done_job.status == "succeeded"

    # ZERO duplicate async_post evaluations!
    evals = store.get_evaluations(trace_id)
    async_evals = [e for e in evals if e.stage == "async_post"]
    assert len(async_evals) == 1

    # Worker graded the ALREADY-REDACTED trace from TraceStore (zero raw PII seen by worker)
    assert len(observed_worker_inputs) == 2
    for seen in observed_worker_inputs:
        assert raw_email not in seen
        assert raw_ssn not in seen
        assert "[REDACTED_EMAIL]" in seen
        assert "[REDACTED_SSN]" in seen


class _NoopAdapter(EnvironmentAdapter):
    def setup(self, seed_config: dict[str, Any]) -> None:
        self._seed = seed_config

    def get_tools(self) -> dict[str, Any]:
        return {"ping": lambda: "pong"}

    def capture_state(self) -> dict[str, Any]:
        return {"ok": True}

    def teardown(self) -> None:
        return None


@pytest.mark.asyncio
async def test_c2_benchmark_and_fixer_jobs_resume_from_checkpoints_after_worker_kill(
    tmp_path: Path,
) -> None:
    """Killing a benchmark worker mid-run resumes from per-trial checkpoints without duplicate trials."""
    store = SQLiteTraceStore(tmp_path / "bench_store")
    queue = SQLiteJobQueue(tmp_path / "bench_store")
    bundle_cfg = _make_demo_bundle()

    reg = VerifierRegistry()
    reg.register(_SimpleVerifier("det_pre", 1.0))
    reg.register(_SimpleVerifier("async_judge", 0.9))
    engine = VerifierEngine(reg, trace_store=store)
    runner = VarianceBenchmarkRunner(engine, store, max_concurrency=1)

    tasks = [
        BenchmarkTask(id="t1", query="Q1"),
        BenchmarkTask(id="t2", query="Q2"),
    ]
    ckpt_path = tmp_path / "checkpoints" / "bench_run_1.jsonl"
    job_id = await enqueue_benchmark_job(
        queue,
        run_id="run-bench-1",
        agent_id="demo_agent",
        agent_version="v1",
        suite_name="val",
        evaluator_digest=bundle_cfg.protected_digest,
        checkpoint_path=str(ckpt_path),
        trials=2,
        max_attempts=3,
    )

    executed_trials: list[tuple[str, int]] = []
    two_done = asyncio.Event()

    async def _resumable_executor(
        ab: AgentBundle, task: BenchmarkTask, _tools: dict[str, Any]
    ) -> ExecutionBundle:
        t_idx = sum(1 for tid, _ in executed_trials if tid == task.id)
        if len(executed_trials) == 2 and not two_done.is_set():
            # Hold here so the test cancels Worker 1 right after 2 trials are checkpointed
            two_done.set()
            await asyncio.sleep(30.0)
        executed_trials.append((task.id, t_idx))
        return ExecutionBundle(
            agent_id=ab.manifest.agent_id,
            agent_version=ab.manifest.version,
            task_input=task.query,
            output="ok",
        )

    async def _bench_handler(job):
        assert job.checkpoint_path is not None
        report = await runner.run_suite(
            suite_name="val",
            agent_bundle=bundle_cfg,
            tasks=tasks,
            adapter_factory=_NoopAdapter,
            execute_agent=_resumable_executor,
            trials_per_task=2,
            checkpoint_path=Path(job.checkpoint_path),
        )
        return {"mean_reward": report.mean_reward, "tasks": len(report.task_stats)}

    t0 = datetime.now(timezone.utc) + timedelta(seconds=1)
    w1 = DurableWorker(queue, worker_id="bench-w1", lease_seconds=30.0, base_backoff_seconds=5.0)
    w1.register_handler("benchmark_run", _bench_handler)

    # Start Worker 1, wait until 2 trials have checkpointed, then KILL Worker 1 mid-run!
    w1_task = asyncio.create_task(w1.process_one(now=t0))
    await asyncio.wait_for(two_done.wait(), timeout=5.0)
    w1_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await w1_task

    assert ckpt_path.exists()
    ckpt_lines = [
        json.loads(line)
        for line in ckpt_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(ckpt_lines) == 2

    # Job is still 'running' under dead Worker 1; Worker 2 reclaims after lease expires and resumes!
    w2 = DurableWorker(queue, worker_id="bench-w2", lease_seconds=30.0, base_backoff_seconds=5.0)
    w2.register_handler("benchmark_run", _bench_handler)
    res2 = await w2.process_one(now=t0 + timedelta(seconds=45))
    assert res2 is not None and res2.status == "succeeded" and res2.attempts == 2
    assert len(executed_trials) == 4  # 2 before kill + 2 resumed; ZERO duplicated trials!

    # Fixer job enqueue idempotency check
    f1 = await enqueue_fixer_job(
        queue,
        run_id="fix-1",
        agent_id="demo_agent",
        baseline_version="v1",
        evaluator_digest=bundle_cfg.protected_digest,
        checkpoint_path=str(tmp_path / "fixer_ckpt.jsonl"),
    )
    f2 = await enqueue_fixer_job(
        queue,
        run_id="fix-1",
        agent_id="demo_agent",
        baseline_version="v1",
        evaluator_digest=bundle_cfg.protected_digest,
        checkpoint_path=str(tmp_path / "fixer_ckpt.jsonl"),
    )
    assert f1 == f2 and f1 != job_id


@pytest.mark.asyncio
async def test_c2_job_status_and_dlq_api_enforces_rbac(tmp_path: Path) -> None:
    """Job Status & DLQ endpoints require reviewer/admin; DLQ retry requires admin + audits."""
    store = SQLiteTraceStore(tmp_path / "api_store")
    queue = SQLiteJobQueue(tmp_path / "api_store")
    verifier = TokenVerifier(hs256_secret=TEST_JWT_SECRET)
    app = create_app(trace_store=store, job_queue=queue, token_verifier=verifier)
    client = TestClient(app)

    jid = await queue.enqueue(
        "stage2_grade", "trace-api-1", {"agent_id": "rag_km_agent"}, max_attempts=1
    )
    await queue.claim_next("w-api")
    await queue.fail(jid, "Permanent provider failure")

    emp_tok = issue_hs256_token(sub="emp1", roles=["employee"], secret=TEST_JWT_SECRET)
    rev_tok = issue_hs256_token(sub="rev1", roles=["reviewer"], secret=TEST_JWT_SECRET)
    adm_tok = issue_hs256_token(sub="adm1", roles=["admin"], secret=TEST_JWT_SECRET)

    # Employee is blocked (403)
    assert client.get("/api/jobs", headers={"Authorization": f"Bearer {emp_tok}"}).status_code == 403
    assert client.get("/api/jobs/dlq", headers={"Authorization": f"Bearer {emp_tok}"}).status_code == 403

    # Reviewer can inspect jobs & DLQ, but cannot retry DLQ (admin only)
    r_list = client.get("/api/jobs", headers={"Authorization": f"Bearer {rev_tok}"})
    assert r_list.status_code == 200
    assert any(j["job_id"] == jid for j in r_list.json()["jobs"])

    r_dlq = client.get("/api/jobs/dlq", headers={"Authorization": f"Bearer {rev_tok}"})
    assert r_dlq.status_code == 200
    assert len(r_dlq.json()["dead_letters"]) == 1

    r_one = client.get(f"/api/jobs/{jid}", headers={"Authorization": f"Bearer {rev_tok}"})
    assert r_one.status_code == 200
    assert r_one.json()["job"]["status"] == "dead_letter"

    assert (
        client.post(f"/api/jobs/{jid}/retry", headers={"Authorization": f"Bearer {rev_tok}"}).status_code
        == 403
    )

    # Admin retries DLQ job -> transitions back to queued + records audit event
    r_retry = client.post(f"/api/jobs/{jid}/retry", headers={"Authorization": f"Bearer {adm_tok}"})
    assert r_retry.status_code == 200
    assert r_retry.json()["job"]["status"] == "queued"
    assert store.verify_audit_chain().valid is True


# ===========================================================================
# C3: Redaction vs. Raw Judge Impact Measurement Script & Doc
# ===========================================================================


@pytest.mark.asyncio
async def test_c3_redaction_judge_impact_study_reproducible() -> None:
    """Measurement script runs cleanly and docs/REDACTION_JUDGE_IMPACT.md documents findings."""
    import importlib.util

    script_path = REPO_ROOT / "scripts" / "measure_redaction_judge_impact.py"
    spec = importlib.util.spec_from_file_location("measure_redaction_judge_impact", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["measure_redaction_judge_impact"] = mod
    spec.loader.exec_module(mod)

    report = await mod.run_measurement()
    assert report["sample_size"] == 12
    assert report["summary"]["citation_validity"]["agreement_rate"] == 1.0
    assert report["summary"]["policy_grounding"]["agreement_rate"] == 1.0

    doc_text = (REPO_ROOT / "docs" / "REDACTION_JUDGE_IMPACT.md").read_text(encoding="utf-8")
    assert "c12_pii_entity_mismatch_edge_case" in doc_text
    assert "100.0%" in doc_text


# ===========================================================================
# C4: Shared Provider/Model Token Bucket & Bounded Judge Concurrency
# ===========================================================================


@pytest.mark.asyncio
async def test_c4_429_burst_throttles_shared_bucket_without_verifier_errors(tmp_path: Path) -> None:
    """A 429 burst slows throughput via shared token bucket instead of causing verifier errors."""
    rate_limiter = TokenBucketRateLimiter(
        default_rps=50.0,
        default_burst=4.0,
        min_rps=5.0,
        default_429_cooldown_seconds=0.03,
    )
    judge_limiter = JudgeConcurrencyLimiter(max_concurrency=2)

    call_state = {"calls": 0}

    def _burst_429_handler(model_spec: str, _sys: str, _usr: str, _jm: bool) -> str:
        call_state["calls"] += 1
        # Inject a 3-call 429 burst at the start
        if call_state["calls"] <= 3:
            raise RetryableProviderError("HTTP 429 Too Many Requests", retry_after_seconds=0.03)
        return json.dumps({"score": 1.0, "passed": True, "explanation": "Grounded."})

    gateway = LLMGateway(
        mock_handler=_burst_429_handler,
        max_retries=5,
        base_backoff_seconds=0.01,
        max_backoff_seconds=0.05,
        rate_limiter=rate_limiter,
    )

    class _LLMJudgeVerifier(Verifier):
        verifier_id = "async_judge"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            resp = await gateway.acomplete(
                model_spec="mock/judge-fast",
                system_prompt="Grade output.",
                user_prompt=bundle.output,
                json_mode=True,
            )
            data = json.loads(resp.text)
            return VerifierResult(
                verifier_id=self.verifier_id,
                mode=spec.mode,
                score=float(data["score"]),
                passed=bool(data["passed"]),
                explanation=str(data["explanation"]),
            )

    reg = VerifierRegistry()
    reg.register(_LLMJudgeVerifier())
    engine = VerifierEngine(reg, judge_limiter=judge_limiter)
    ab = _make_demo_bundle()

    async def _grade_one(i: int):
        b = ExecutionBundle(
            agent_id="demo_agent",
            agent_version="v1",
            task_input=f"Q{i}",
            output=f"Answer {i}",
        )
        return await engine.evaluate_stage(
            b, ab, modes=("async_post",), stage="async_post", enforce_blocking_timeout=False
        )

    # Fan out 8 concurrent judge evaluations during a 429 burst
    records = await asyncio.gather(*[_grade_one(i) for i in range(8)])

    # ZERO verifier errors despite the 429 burst!
    assert all(not r.has_verifier_errors for r in records)
    assert all(r.cumulative_reward == 1.0 for r in records)

    # Shared bucket absorbed the 429 burst by slowing throughput
    st = rate_limiter.stats("mock", "judge-fast")
    assert st["rate_limit_events"] == 3
    assert st["total_wait_seconds"] > 0.0

    # Judge concurrency was strictly bounded at <= 2 even with 8 concurrent tasks
    assert judge_limiter.peak_active <= 2
    assert judge_limiter.total_acquisitions == 8
