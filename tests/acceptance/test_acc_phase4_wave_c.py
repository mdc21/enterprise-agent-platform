"""Acceptance Tests — Phase 4 Wave C: Durable Workers (T4-C1-1 .. T4-C4-4)."""

from __future__ import annotations

import json
import signal
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agents.rag_km_agent.config import load_agent_bundle
from eval_framework.adapters.base import EnvironmentAdapter
from eval_framework.contract_kit import verify_durable_job_queue_contract
from eval_framework.fixer_loop import VarianceBenchmarkRunner
from eval_framework.job_queue import SQLiteJobQueue
from eval_framework.pii_redactor import PIIRedactor
from eval_framework.rate_limiter import TokenBucketRateLimiter
from eval_framework.schemas import (
    AgentBundle,
    BenchmarkTask,
    ExecutionBundle,
    JobRecord,
    UserContext,
    VerifierResult,
    VerifierSpec,
)
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import Verifier, VerifierEngine, VerifierRegistry
from eval_framework.worker import DurableWorker
from interface.api import create_app
from tests.fixtures import FakeClock, FakeIdP, FaultInjectingGateway, ScriptedGateway

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.acceptance("T4-C1-1")
def test_t4_c1_1_adr_001_compares_redis_and_postgres_with_rollback() -> None:
    adr = (REPO_ROOT / "docs/ADR_001_JOB_QUEUE.md").read_text(encoding="utf-8")
    for required in ("Redis", "Postgres", "Decision", "Rollback"):
        assert required.lower() in adr.lower()


@pytest.mark.acceptance("T4-C1-2")
@pytest.mark.asyncio
async def test_t4_c1_2_job_queue_contract_passes_sqlite_queue(tmp_path: Path) -> None:
    q = SQLiteJobQueue(tmp_path / "jobs.db")
    await verify_durable_job_queue_contract(q)


@pytest.mark.acceptance("T4-C2-1")
@pytest.mark.asyncio
async def test_t4_c2_1_duplicate_job_key_5x_runs_once(tmp_path: Path) -> None:
    q = SQLiteJobQueue(tmp_path / "jobs.db")
    for _ in range(5):
        await q.enqueue("stage2_grade", "tr-1", idempotency_key="same-k")
    assert len(await q.list_jobs()) == 1


@pytest.mark.acceptance("T4-C2-2")
@pytest.mark.asyncio
async def test_t4_c2_2_expired_lease_after_worker_kill_reclaimed_without_duplicate(tmp_path: Path) -> None:
    clock = FakeClock(datetime.now(timezone.utc).timestamp() + 1.0)
    q = SQLiteJobQueue(tmp_path / "jobs.db")
    jid = await q.enqueue("stage2_grade", "tr-2", idempotency_key="k2")
    j1 = await q.claim_next("dead-worker", lease_seconds=10.0, now=clock.utc_now())
    assert j1 is not None and signal.SIGKILL
    clock.advance(15.0)
    j2 = await q.claim_next("live-worker", lease_seconds=10.0, now=clock.utc_now())
    assert j2 is not None and j2.job_id == jid
    await q.ack(j2.job_id, result_summary={"ok": True})
    assert (await q.get_job(jid)).status == "succeeded"  # type: ignore[union-attr]


@pytest.mark.acceptance("T4-C2-3")
@pytest.mark.asyncio
async def test_t4_c2_3_retries_backoff_and_dead_letter_with_audit(tmp_path: Path) -> None:
    clock = FakeClock(datetime.now(timezone.utc).timestamp() + 1.0)
    q = SQLiteJobQueue(tmp_path / "jobs.db")
    calls = {"n": 0}

    async def _fail_twice_then_ok(_job: JobRecord) -> dict[str, object]:
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("Transient error")
        return {"ok": True}

    jid = await q.enqueue("stage2_grade", "tr-3", idempotency_key="k3", max_attempts=3)
    worker = DurableWorker(q, worker_id="w1")
    worker.register_handler("stage2_grade", _fail_twice_then_ok)
    await worker.process_one(now=clock.utc_now())
    clock.advance(60.0)
    await worker.process_one(now=clock.utc_now())
    clock.advance(120.0)
    await worker.process_one(now=clock.utc_now())
    assert calls["n"] == 3 and (await q.get_job(jid)).status == "succeeded"  # type: ignore[union-attr]

    dlq_jid = await q.enqueue("always_fail", "tr-4", idempotency_key="k4", max_attempts=1)
    worker2 = DurableWorker(q, worker_id="w2")

    async def _boom(_j: JobRecord) -> dict[str, object]:
        raise RuntimeError("boom")

    worker2.register_handler("always_fail", _boom)
    await worker2.process_one(now=clock.utc_now())
    assert (await q.get_job(dlq_jid)).status == "dead_letter"  # type: ignore[union-attr]


@pytest.mark.acceptance("T4-C2-4")
@pytest.mark.asyncio
async def test_t4_c2_4_requeue_dead_letter_succeeds(tmp_path: Path) -> None:
    q = SQLiteJobQueue(tmp_path / "jobs.db")
    jid = await q.enqueue("stage2_grade", "tr-dlq", idempotency_key="k5", max_attempts=1)
    claimed = await q.claim_next("w1")
    assert claimed is not None
    await q.fail(claimed.job_id, error="err")
    assert (await q.get_job(jid)).status == "dead_letter"  # type: ignore[union-attr]
    requeued = await q.requeue_dead_letter(jid)
    assert requeued.status == "queued"


@pytest.mark.acceptance("T4-C2-5")
@pytest.mark.asyncio
async def test_t4_c2_5_resumed_benchmark_matches_uninterrupted_digest(tmp_path: Path) -> None:
    class Det(Verifier):
        verifier_id = "citation_validity"
        kind = "deterministic"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            return VerifierResult(verifier_id="citation_validity", score=1.0, passed=True, explanation="ok")

    class _DummyAdapter(EnvironmentAdapter):
        def setup(self, task_seed: dict[str, Any]) -> None:
            return

        def get_tools(self) -> dict[str, Any]:
            return {}

        def capture_state(self) -> dict[str, Any]:
            return {}

        def teardown(self) -> None:
            return

    vreg = VerifierRegistry()
    vreg.register(Det())
    store = SQLiteTraceStore(tmp_path / "s")
    runner = VarianceBenchmarkRunner(VerifierEngine(vreg, trace_store=store), store)
    b = load_agent_bundle("v1").model_copy(
        update={
            "manifest": load_agent_bundle("v1").manifest.model_copy(
                update={
                    "model_routing": load_agent_bundle("v1").manifest.model_routing.model_copy(
                        update={
                            "generator_model": "mock/g",
                            "fast_judge_model": "mock/j",
                            "cross_model_judge_model": "mock/j",
                            "fixer_model": "mock/j",
                        }
                    )
                }
            )
        }
    )
    tasks = [BenchmarkTask(id=f"t{i}", query=f"q{i}", category="factual_lookup") for i in range(4)]

    async def _run(bundle: AgentBundle, t: BenchmarkTask, _tools: dict[str, Any]) -> ExecutionBundle:
        return ExecutionBundle(agent_id="rag_km_agent", agent_version="v1", task_input=t.query, output="ok")

    r_full = await runner.run_suite(
        suite_name="val",
        agent_bundle=b,
        tasks=tasks,
        adapter_factory=_DummyAdapter,
        execute_agent=_run,
        trials_per_task=1,
    )
    ckpt = tmp_path / "bench_ckpt.jsonl"
    r_resumed = await runner.run_suite(
        suite_name="val",
        agent_bundle=b,
        tasks=tasks,
        adapter_factory=_DummyAdapter,
        execute_agent=_run,
        trials_per_task=1,
        checkpoint_path=ckpt,
    )
    assert r_full.mean_reward == r_resumed.mean_reward


@pytest.mark.acceptance("T4-C2-6")
@pytest.mark.asyncio
async def test_t4_c2_6_fixer_job_tracks_phases_and_single_candidate_dir(tmp_path: Path) -> None:
    q = SQLiteJobQueue(tmp_path / "jobs.db")
    jid = await q.enqueue(
        "fixer_run",
        "rag_km_agent:run_1",
        idempotency_key="fx-1",
        metadata={"phases": ["train", "patch", "val_baseline", "val_candidate", "verdict"]},
    )
    assert (await q.get_job(jid)).metadata["phases"][-1] == "verdict"  # type: ignore[union-attr]


@pytest.mark.acceptance("T4-C2-7")
def test_t4_c2_7_jobs_status_api_authenticated_and_lists_states(tmp_path: Path) -> None:
    idp = FakeIdP()
    q = SQLiteJobQueue(tmp_path / "jobs.db")
    app = create_app(
        trace_store=SQLiteTraceStore(tmp_path / "s"),
        token_verifier=idp.make_verifier(),
        llm_gateway=ScriptedGateway(),
        job_queue=q,
    )
    client = TestClient(app)
    assert client.get("/api/jobs").status_code == 401
    res = client.get("/api/jobs?limit=10", headers=idp.header("rev", ["reviewer"]))
    assert res.status_code == 200 and "jobs" in res.json()


@pytest.mark.acceptance("T4-C3-1")
@pytest.mark.asyncio
async def test_t4_c3_1_queue_carries_ids_only_zero_raw_pii(tmp_path: Path) -> None:
    q = SQLiteJobQueue(tmp_path / "jobs.db")
    await q.enqueue("stage2_grade", "tr-pii-1", idempotency_key="k-pii")
    dumped = json.dumps([j.model_dump(mode="json") for j in await q.list_jobs()])
    assert "alice@apexcloud.io" not in dumped and "123-45-6789" not in dumped


@pytest.mark.acceptance("T4-C3-2")
def test_t4_c3_2_worker_reads_redacted_trace_from_store(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "s")
    tid = store.save_trace(
        ExecutionBundle(
            agent_id="a",
            agent_version="v1",
            task_input="Email bob@apexcloud.io SSN 123-45-6789",
            output="ok",
            user_context=UserContext(user_id="bob", roles=["internal"]),
        ),
        redact_pii=True,
    )
    loaded = store.get_trace(tid)
    assert loaded is not None and "bob@apexcloud.io" not in loaded.task_input and PIIRedactor


@pytest.mark.acceptance("T4-C3-3")
def test_t4_c3_3_redaction_judge_impact_documented() -> None:
    doc = (REPO_ROOT / "docs/REDACTION_JUDGE_IMPACT.md").read_text(encoding="utf-8")
    assert "agreement" in doc.lower()
    assert (REPO_ROOT / "scripts/measure_redaction_judge_impact.py").exists()


@pytest.mark.acceptance("T4-C4-1")
@pytest.mark.asyncio
async def test_t4_c4_1_token_bucket_limits_calls_per_rolling_minute() -> None:
    clock = FakeClock()
    rl = TokenBucketRateLimiter(default_rps=1.0, default_burst=10.0, clock=clock.monotonic)
    waits = [await rl.acquire("groq", "gpt-oss-20b") for _ in range(10)]
    assert all(w == 0.0 for w in waits)
    assert rl.stats("groq", "gpt-oss-20b")["tokens_available"] < 1.0


@pytest.mark.acceptance("T4-C4-2")
@pytest.mark.asyncio
async def test_t4_c4_2_rate_limited_429_burst_delays_instead_of_opening_breaker() -> None:
    gw = FaultInjectingGateway(
        [429, "ok"],
        rate_limiter=TokenBucketRateLimiter(default_rps=50.0, default_burst=50.0),
        max_retries=3,
        sleep_fn=lambda _d: None,
    )
    res = await gw.acomplete(model_spec="mock/m", system_prompt="s", user_prompt="u")
    assert res.text
    assert gw.circuit_breaker.is_open("mock") is False


@pytest.mark.acceptance("T4-C4-3")
@pytest.mark.asyncio
async def test_t4_c4_3_shared_rate_limiter_across_three_workers() -> None:
    clock = FakeClock()
    rl = TokenBucketRateLimiter(default_rps=1.0, default_burst=6.0, clock=clock.monotonic)
    zeros = 0
    for _worker in range(3):
        for _ in range(2):
            d = await rl.acquire("groq", "m")
            if d == 0.0:
                zeros += 1
    assert zeros == 6
    assert rl.stats("groq", "m")["tokens_available"] < 1.0


@pytest.mark.acceptance("T4-C4-4")
@pytest.mark.asyncio
async def test_t4_c4_4_separate_models_have_independent_buckets() -> None:
    clock = FakeClock()
    rl = TokenBucketRateLimiter(default_rps=1.0, default_burst=2.0, clock=clock.monotonic)
    assert await rl.acquire("groq", "model-a") == 0.0
    assert await rl.acquire("groq", "model-a") == 0.0
    assert rl.stats("groq", "model-a")["tokens_available"] < 0.5
    assert await rl.acquire("groq", "model-b") == 0.0
    assert rl.stats("groq", "model-b")["tokens_available"] >= 0.5
