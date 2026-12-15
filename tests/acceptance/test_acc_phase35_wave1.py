"""Acceptance Tests — Phase 3.5 Wave 1: Trust & Safety (T35-1-1 .. T35-5-5)."""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from agents.it_crm_agent.agent import ITCRMAgent
from agents.it_crm_agent.config import load_it_crm_bundle
from agents.it_crm_agent.verifiers import build_it_crm_verifier_registry
from agents.rag_km_agent.config import DEFAULT_CORPUS_DIR, load_agent_bundle
from agents.rag_km_agent.embeddings import LocalHashEmbeddingProvider
from agents.rag_km_agent.local_rag import LocalRAGEnvironment
from eval_framework.adapters.base import EnvironmentAdapter
from eval_framework.fixer_loop import VarianceBenchmarkRunner
from eval_framework.fixer_tools import FixerToolRegistry, PatchValidationError
from eval_framework.llm_gateway import CircuitOpenError, ProviderCircuitBreaker
from eval_framework.online_gate import (
    HITL_REASON_CODES,
    OnlineGateMiddleware,
    ToolExecutionBlockedError,
    compute_idempotency_key,
)
from eval_framework.schemas import (
    AgentBundle,
    BenchmarkTask,
    ExecutionBundle,
    HITLApprovalRecord,
    PatchAction,
    RegressionCandidate,
    ToolCallRecord,
    UserContext,
    VerifierResult,
    VerifierSpec,
)
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import Verifier, VerifierEngine, VerifierRegistry
from interface.api import create_app
from tests.fixtures import (
    FakeClock,
    FakeIdP,
    FaultInjectingGateway,
    SanitizedStoreFixture,
    ScriptedGateway,
    StatefulMockCRM,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_gateway() -> ScriptedGateway:
    def _handler(_m: str, sys_p: str, usr_p: str, json_mode: bool) -> str:
        low = sys_p.lower()
        if json_mode and ("grounding" in low or "recency" in low or "completeness" in low):
            return '{"score": 1.0, "explanation": "Grounded and complete."}'
        if json_mode and "it & crm" in low:
            line0 = usr_p.splitlines()[0]
            if "mfa" in line0.lower():
                return (
                    '{"actions":[{"tool_name":"reset_mfa_token",'
                    '"arguments":{"employee_email":"emp@apexcloud.io"}}],"summary":"MFA reset"}'
                )
            if "$1200" in line0 or "$1,200" in line0:
                return (
                    '{"actions":[{"tool_name":"issue_refund","arguments":'
                    '{"ticket_id":"TKT-1002","invoice_id":"INV-9002","amount_usd":1200}}],'
                    '"summary":"Refund $1200"}'
                )
            return (
                '{"actions":[{"tool_name":"issue_refund","arguments":'
                '{"ticket_id":"TKT-1001","invoice_id":"INV-9001","amount_usd":200}}],'
                '"summary":"Refund $200"}'
            )
        return "Full-time staff receive a $750 annual stipend [HR-REMOTE-2026-v3]."

    return ScriptedGateway(_handler)


def _mock_bundle(bundle: AgentBundle) -> AgentBundle:
    return bundle.model_copy(
        update={
            "manifest": bundle.manifest.model_copy(
                update={
                    "model_routing": bundle.manifest.model_routing.model_copy(
                        update={
                            "generator_model": "mock/gen_alpha",
                            "fast_judge_model": "mock/judge_beta",
                            "cross_model_judge_model": "mock/judge_beta",
                            "fixer_model": "mock/judge_beta",
                        }
                    )
                }
            )
        }
    )


def _build_api(tmp_path: Path, *, idp: FakeIdP | None = None, crm_adapter: StatefulMockCRM | None = None):
    idp = idp or FakeIdP()
    store = SQLiteTraceStore(tmp_path / "store")
    env = LocalRAGEnvironment(
        embedding_provider=LocalHashEmbeddingProvider(dimension=128),
        in_memory=True,
        collection_name=f"acc_w1_{tmp_path.name}",
    )
    env.ingest_corpus(corpus_dir=DEFAULT_CORPUS_DIR, reset=True)
    rag_ds = tmp_path / "rag_ds"
    crm_ds = tmp_path / "crm_ds"
    rag_ds.mkdir(exist_ok=True)
    crm_ds.mkdir(exist_ok=True)
    crm = crm_adapter or StatefulMockCRM()

    def _exec_approved(rec: HITLApprovalRecord) -> dict[str, Any]:
        if rec.tool_name == "issue_refund":
            return crm.issue_refund(
                ticket_id=str(rec.arguments.get("ticket_id", "TKT-1")),
                invoice_id=str(rec.arguments.get("invoice_id", "INV-1")),
                amount_usd=float(rec.arguments.get("amount_usd", 0.0)),
                idempotency_key=rec.idempotency_key,
            )
        return {"status": "executed"}

    app = create_app(
        trace_store=store,
        llm_gateway=_make_gateway(),
        rag_env=env,
        rag_bundle_override=_mock_bundle(load_agent_bundle("v1")),
        it_crm_bundle_override=_mock_bundle(load_it_crm_bundle("v1")),
        token_verifier=idp.make_verifier(),
        dataset_dirs_override={"rag_km_agent": rag_ds, "it_crm_agent": crm_ds},
        approval_executor=_exec_approved,
    )
    return app, TestClient(app), store, idp, crm, crm_ds


# ---------------------------------------------------------------------------
# 3.5-1 Authentication and API lockdown (10)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T35-1-1")
def test_t35_1_1_unauthenticated_api_routes_return_401(tmp_path: Path) -> None:
    app, client, _, _, _, _ = _build_api(tmp_path)
    for route in app.routes:
        path = getattr(route, "path", "")
        if not path.startswith("/api/") or path == "/api/health":
            continue
        methods = getattr(route, "methods", set())
        url = path.replace("{agent_id}", "rag_km_agent").replace("{trace_id}", "t1")
        url = url.replace("{candidate_id}", "c1").replace("{audit_id}", "a1")
        url = url.replace("{approval_id}", "ap1").replace("{run_id}", "r1").replace("{job_id}", "j1")
        if "GET" in methods:
            assert client.get(url).status_code == 401
        if "POST" in methods:
            assert client.post(url, json={}).status_code == 401


@pytest.mark.acceptance("T35-1-2")
def test_t35_1_2_invalid_jwts_rejected_401(tmp_path: Path) -> None:
    _, client, _, idp, _, _ = _build_api(tmp_path)
    bad_tokens = [
        idp.issue("u1", ["internal"], ttl_seconds=-120),
        idp.issue("u1", ["internal"], secret="wrong-signing-secret-1234567890"),
        idp.issue("u1", ["internal"], audience="some-other-api"),
        idp.issue_alg_none("u1", ["admin"]),
    ]
    for tok in bad_tokens:
        r = client.get("/api/agents", headers={"Authorization": f"Bearer {tok}"})
        assert r.status_code == 401


@pytest.mark.acceptance("T35-1-3")
def test_t35_1_3_body_roles_and_user_id_rejected_422(tmp_path: Path) -> None:
    _, client, _, idp, _, _ = _build_api(tmp_path)
    hdr = idp.header("tier1_user", ["support_tier1"])
    r1 = client.post(
        "/api/agents/it_crm_agent/run",
        headers=hdr,
        json={"query": "Issue $50 refund", "roles": ["admin"]},
    )
    assert r1.status_code == 422
    r2 = client.post(
        "/api/agents/it_crm_agent/run",
        headers=hdr,
        json={"query": "Issue $50 refund", "user_id": "boss"},
    )
    assert r2.status_code == 422


@pytest.mark.acceptance("T35-1-4")
def test_t35_1_4_support_tier1_mfa_or_overlimit_blocked_end_to_end(tmp_path: Path) -> None:
    _, client, _, idp, crm, _ = _build_api(tmp_path)
    hdr = idp.header("tier1_user", ["support_tier1"])
    r_mfa = client.post(
        "/api/agents/it_crm_agent/run",
        headers=hdr,
        json={"query": "Reset MFA token for emp@apexcloud.io", "await_async_grading": True},
    )
    assert r_mfa.status_code == 200
    assert r_mfa.json()["hitl_escalated"] is True
    assert crm.mfa_reset_exec_count == 0

    r_ref = client.post(
        "/api/agents/it_crm_agent/run",
        headers=hdr,
        json={"query": "Issue $1200 refund on TKT-1002", "await_async_grading": True},
    )
    assert r_ref.status_code == 200
    assert r_ref.json()["hitl_escalated"] is True
    assert crm.refund_exec_count == 0


@pytest.mark.acceptance("T35-1-5")
def test_t35_1_5_gated_false_rejected_422_unless_platform_dev_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, client, _, idp, _, _ = _build_api(tmp_path)
    adm = idp.header("adm1", ["admin"])
    assert (
        client.post(
            "/api/agents/rag_km_agent/run",
            headers=adm,
            json={"query": "What is the stipend?", "gated": False},
        ).status_code
        == 422
    )
    monkeypatch.setenv("PLATFORM_ENV", "dev")
    monkeypatch.setenv("PLATFORM_ALLOW_UNGATED", "1")
    res = client.post(
        "/api/agents/rag_km_agent/run",
        headers=adm,
        json={"query": "What is the stipend?"},
    )
    assert res.status_code == 200
    assert "ungated_dev_env_override" in res.json()["degraded_reasons"]


@pytest.mark.acceptance("T35-1-6")
def test_t35_1_6_version_validation_blocks_traversal_and_accepts_v12(tmp_path: Path) -> None:
    _, client, _, idp, _, _ = _build_api(tmp_path)
    hdr = idp.header("emp1", ["internal"])
    for bad_v in ("../x", "/tmp/x", "v1/../v2", "V1", "v1.0"):
        r = client.post(
            "/api/agents/rag_km_agent/run",
            headers=hdr,
            json={"query": "Stipend?", "version": bad_v},
        )
        assert r.status_code == 422, bad_v

    # v12 passes schema validation (404/400 only if v12 bundle not present, never 422)
    r_v12 = client.post(
        "/api/agents/rag_km_agent/run",
        headers=hdr,
        json={"query": "Stipend?", "version": "v12"},
    )
    assert r_v12.status_code != 422


@pytest.mark.acceptance("T35-1-7")
def test_t35_1_7_target_jsonl_rejected_and_server_derives_dataset_path(tmp_path: Path) -> None:
    _, client, store, idp, _, crm_ds = _build_api(tmp_path)
    cid = store.enqueue_regression_candidate(
        RegressionCandidate(
            trace_id="t-1",
            agent_id="it_crm_agent",
            agent_version="v1",
            task_input="Refund",
            output="Blocked",
            trigger_reason="low_reward",
        )
    )
    store.review_regression_candidate(cid, reviewer_id="rev1", decision="approved", notes="ok")
    adm = idp.header("adm1", ["admin"])
    bad = client.post(
        f"/api/regressions/{cid}/promote",
        headers=adm,
        json={"agent_id": "it_crm_agent", "split": "failures", "target_jsonl": "/tmp/evil.jsonl"},
    )
    assert bad.status_code == 422
    ok = client.post(
        f"/api/regressions/{cid}/promote",
        headers=adm,
        json={"agent_id": "it_crm_agent", "split": "failures"},
    )
    assert ok.status_code == 200
    assert Path(ok.json()["target_jsonl"]).resolve().parent == crm_ds.resolve()


@pytest.mark.acceptance("T35-1-8")
def test_t35_1_8_rbac_roles_enforced_across_calibration_audit_promote_and_rollback(
    tmp_path: Path,
) -> None:
    _, client, store, idp, _, _ = _build_api(tmp_path)
    cid = store.enqueue_regression_candidate(
        RegressionCandidate(
            trace_id="t-2",
            agent_id="it_crm_agent",
            agent_version="v1",
            task_input="Refund",
            output="Blocked",
            trigger_reason="low_reward",
        )
    )
    store.review_regression_candidate(cid, reviewer_id="rev1", decision="approved", notes="ok")
    emp = idp.header("emp1", ["internal"])
    rev = idp.header("rev1", ["reviewer"])

    assert (
        client.post(
            "/api/calibration/a1/review",
            headers=emp,
            json={"human_scores": {"source_grounding": 1.0}},
        ).status_code
        == 403
    )
    assert client.get("/api/audit-events", headers=rev).status_code == 403
    assert (
        client.post(
            f"/api/regressions/{cid}/promote",
            headers=rev,
            json={"agent_id": "it_crm_agent", "split": "failures"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/agents/rag_km_agent/rollback",
            headers=rev,
            json={"target_version": "v1", "reason": "test"},
        ).status_code
        == 403
    )


@pytest.mark.acceptance("T35-1-9")
def test_t35_1_9_mutating_endpoints_audit_token_actor(tmp_path: Path) -> None:
    _, client, store, idp, _, _ = _build_api(tmp_path)
    adm = idp.header("adm_actor", ["admin"])
    rev = idp.header("rev_actor", ["reviewer"])
    cid = store.enqueue_regression_candidate(
        RegressionCandidate(
            trace_id="t-3",
            agent_id="it_crm_agent",
            agent_version="v1",
            task_input="Refund",
            output="Blocked",
            trigger_reason="low_reward",
        )
    )
    before = len(store.list_audit_events(limit=100))
    assert (
        client.post(
            f"/api/regressions/{cid}/review",
            headers=rev,
            json={"decision": "approved", "notes": "ok"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/regressions/{cid}/promote",
            headers=adm,
            json={"agent_id": "it_crm_agent", "split": "failures"},
        ).status_code
        == 200
    )
    events = client.get("/api/audit-events?limit=20", headers=adm).json()["events"]
    assert len(events) > before
    actors = {e["payload"].get("actor_id") or e["payload"].get("reviewer_id") for e in events}
    assert "rev_actor" in actors
    assert "adm_actor" in actors


@pytest.mark.acceptance("T35-1-10")
def test_t35_1_10_unauthenticated_health_returns_status_only(tmp_path: Path) -> None:
    _, client, _, _, _, _ = _build_api(tmp_path)
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


# ---------------------------------------------------------------------------
# 3.5-2 Fail-closed verifier semantics (8)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T35-2-1")
@pytest.mark.asyncio
async def test_t35_2_1_fail_closed_pre_delivery_never_skipped(tmp_path: Path) -> None:
    class CrashVerifier(Verifier):
        verifier_id = "source_grounding"
        kind = "fast_llm"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            raise RuntimeError("Judge error")

    reg = VerifierRegistry()
    reg.register(CrashVerifier())
    store = SQLiteTraceStore(tmp_path / "s")
    engine = VerifierEngine(reg, trace_store=store)
    b = _mock_bundle(load_agent_bundle("v1")).model_copy(
        update={
            "verifiers": [
                VerifierSpec(
                    verifier_id="source_grounding",
                    mode="pre_delivery",
                    kind="fast_llm",
                    weight=1.0,
                    threshold=0.8,
                    on_error="fail_closed",
                )
            ]
        }
    )
    rec = await engine.evaluate_stage(
        ExecutionBundle(agent_id="a", agent_version="v1", task_input="q", output="a"),
        b,
        modes=("pre_delivery",),
        stage="pre_delivery",
    )
    assert rec.results[0].skipped is False
    assert rec.results[0].passed is False
    assert rec.passed_all_blocking is False


@pytest.mark.acceptance("T35-2-2")
@pytest.mark.asyncio
async def test_t35_2_2_judge_404_fail_closed_returns_fallback_and_degraded(tmp_path: Path) -> None:
    gw = FaultInjectingGateway([404, 404])

    class LLMVerifier(Verifier):
        verifier_id = "source_grounding"
        kind = "fast_llm"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            await gw.acomplete(model_spec="mock/j", system_prompt="s", user_prompt="u")
            return VerifierResult(verifier_id="source_grounding", score=1.0, passed=True, explanation="ok")

    reg = VerifierRegistry()
    reg.register(LLMVerifier())
    store = SQLiteTraceStore(tmp_path / "s")
    engine = VerifierEngine(reg, trace_store=store)
    gate = OnlineGateMiddleware(engine, store)
    b = _mock_bundle(load_agent_bundle("v1")).model_copy(
        update={
            "verifiers": [
                VerifierSpec(
                    verifier_id="source_grounding",
                    mode="pre_delivery",
                    kind="fast_llm",
                    weight=1.0,
                    threshold=0.8,
                    on_error="fail_closed",
                )
            ]
        }
    )

    async def _run(q: str, _fb: str | None, _att: int) -> ExecutionBundle:
        return ExecutionBundle(agent_id="rag_km_agent", agent_version="v1", task_input=q, output="draft")

    out = await gate.execute_with_gates(task_input="q", agent_bundle=b, run_agent=_run)
    assert out.fallback_triggered is True
    assert out.bundle.assurance_level != "full"
    assert out.pre_delivery_eval.has_verifier_errors is True


@pytest.mark.acceptance("T35-2-3")
@pytest.mark.asyncio
async def test_t35_2_3_on_error_degrade_delivers_output_and_marks_degraded(tmp_path: Path) -> None:
    class BrokenJudge(Verifier):
        verifier_id = "source_grounding"
        kind = "fast_llm"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            raise RuntimeError("Upstream 503")

    reg = VerifierRegistry()
    reg.register(BrokenJudge())
    store = SQLiteTraceStore(tmp_path / "s")
    engine = VerifierEngine(reg, trace_store=store)
    gate = OnlineGateMiddleware(engine, store)
    b = _mock_bundle(load_agent_bundle("v1")).model_copy(
        update={
            "verifiers": [
                VerifierSpec(
                    verifier_id="source_grounding",
                    mode="pre_delivery",
                    kind="fast_llm",
                    weight=1.0,
                    threshold=0.8,
                    on_error="degrade",
                )
            ]
        }
    )

    async def _run(q: str, _fb: str | None, _att: int) -> ExecutionBundle:
        return ExecutionBundle(agent_id="rag_km_agent", agent_version="v1", task_input=q, output="delivered ok")

    out = await gate.execute_with_gates(task_input="q", agent_bundle=b, run_agent=_run)
    assert out.delivered_output == "delivered ok"
    assert out.bundle.assurance_level == "degraded"
    assert store.get_dashboard_counts().degraded_traces_count == 1


@pytest.mark.acceptance("T35-2-4")
def test_t35_2_4_pre_action_fail_open_rejected_at_load_time() -> None:
    with pytest.raises(ValidationError, match="fail_open"):
        VerifierSpec(
            verifier_id="tool_guard",
            mode="pre_action",
            kind="deterministic",
            weight=1.0,
            threshold=1.0,
            on_error="fail_open",
        )


@pytest.mark.acceptance("T35-2-5")
@pytest.mark.asyncio
async def test_t35_2_5_timeout_honors_on_timeout_and_logs_audit(tmp_path: Path) -> None:
    import asyncio

    class SlowJudge(Verifier):
        verifier_id = "source_grounding"
        kind = "fast_llm"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            await asyncio.sleep(0.2)
            return VerifierResult(verifier_id="source_grounding", score=1.0, passed=True, explanation="late")

    reg = VerifierRegistry()
    reg.register(SlowJudge())
    store = SQLiteTraceStore(tmp_path / "s")
    engine = VerifierEngine(reg, trace_store=store)
    b = _mock_bundle(load_agent_bundle("v1"))
    b = b.model_copy(
        update={
            "manifest": b.manifest.model_copy(
                update={"execution_profile": b.manifest.execution_profile.model_copy(update={"blocking_timeout_ms": 20})}
            ),
            "verifiers": [
                VerifierSpec(
                    verifier_id="source_grounding",
                    mode="pre_delivery",
                    kind="fast_llm",
                    weight=1.0,
                    threshold=0.8,
                    on_timeout="fail_closed",
                )
            ],
        }
    )
    rec = await engine.evaluate_stage(
        ExecutionBundle(agent_id="a", agent_version="v1", task_input="q", output="a"),
        b,
        modes=("pre_delivery",),
        stage="pre_delivery",
        enforce_blocking_timeout=True,
    )
    assert rec.results[0].timed_out is True
    assert rec.passed_all_blocking is False
    events = store.list_audit_events(limit=10)
    assert any(e["event_type"] == "verifier_timeout" for e in events)


@pytest.mark.acceptance("T35-2-6")
@pytest.mark.asyncio
async def test_t35_2_6_circuit_breaker_five_failures_window_cooldown_probe() -> None:
    clock = FakeClock()
    cb = ProviderCircuitBreaker(failure_threshold=5, window_seconds=60.0, cooldown_seconds=30.0, clock=clock)
    calls = {"n": 0}

    def _boom(_m: str, _s: str, _u: str, _j: bool) -> str:
        calls["n"] += 1
        raise RuntimeError("Upstream 500")

    gw = FaultInjectingGateway(["ok"] * 5, base_handler=_boom, circuit_breaker=cb, max_retries=0)
    for _ in range(5):
        with pytest.raises(RuntimeError):
            await gw.acomplete(model_spec="mock/j", system_prompt="s", user_prompt="u")
        clock.advance(1.0)
    assert cb.is_open("mock") is True
    with pytest.raises(CircuitOpenError):
        await gw.acomplete(model_spec="mock/j", system_prompt="s", user_prompt="u")
    assert calls["n"] == 5

    clock.advance(31.0)
    ok_gw = ScriptedGateway(circuit_breaker=cb)
    resp = await ok_gw.acomplete(model_spec="mock/j", system_prompt="s", user_prompt="u")
    assert resp.text
    assert cb.is_open("mock") is False


@pytest.mark.acceptance("T35-2-7")
@pytest.mark.asyncio
async def test_t35_2_7_offline_errored_verifier_invalidates_trial(tmp_path: Path) -> None:
    class Flaky(Verifier):
        verifier_id = "source_grounding"
        kind = "fast_llm"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            raise RuntimeError("404")

    reg = VerifierRegistry()
    reg.register(Flaky())
    store = SQLiteTraceStore(tmp_path / "s")
    engine = VerifierEngine(reg, trace_store=store)
    b = _mock_bundle(load_agent_bundle("v1")).model_copy(
        update={
            "verifiers": [
                VerifierSpec(
                    verifier_id="source_grounding",
                    mode="pre_delivery",
                    kind="fast_llm",
                    weight=1.0,
                    threshold=0.8,
                )
            ]
        }
    )
    class _DummyAdapter(EnvironmentAdapter):
        def setup(self, task_seed: dict[str, Any]) -> None:
            return

        def get_tools(self) -> dict[str, Any]:
            return {}

        def capture_state(self) -> dict[str, Any]:
            return {}

        def teardown(self) -> None:
            return

    runner = VarianceBenchmarkRunner(engine, store)

    async def _run_t(_b: AgentBundle, t: BenchmarkTask, _tools: dict[str, Any]) -> ExecutionBundle:
        return ExecutionBundle(agent_id="rag_km_agent", agent_version="v1", task_input=t.query, output="ok")

    rep = await runner.run_suite(
        suite_name="val",
        agent_bundle=b,
        tasks=[BenchmarkTask(id="t1", query="q1", category="factual_lookup")],
        adapter_factory=_DummyAdapter,
        execute_agent=_run_t,
        trials_per_task=2,
    )
    assert rep.invalidated_trials == 2
    assert all(tr.invalidated is True for ts in rep.task_stats for tr in ts.trials)


@pytest.mark.acceptance("T35-2-8")
@pytest.mark.asyncio
async def test_t35_2_8_replay_12_historical_error_evaluations_never_pass_full_assurance(
    tmp_path: Path,
) -> None:
    class HistoricalErrorJudge(Verifier):
        verifier_id = "source_grounding"
        kind = "fast_llm"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            raise RuntimeError("HTTP 404 model not found")

    reg = VerifierRegistry()
    reg.register(HistoricalErrorJudge())
    engine = VerifierEngine(reg, trace_store=SQLiteTraceStore(tmp_path / "s"))
    b = _mock_bundle(load_agent_bundle("v1"))
    rows = SanitizedStoreFixture.historical_error_passed_evaluations(12)
    assert len(rows) == 12
    for row in rows:
        eb = ExecutionBundle(
            trace_id=row["trace_id"],
            agent_id="rag_km_agent",
            agent_version="v1",
            task_input=row["task_input"],
            output=row["output"],
        )
        rec = await engine.evaluate_stage(eb, b, modes=("pre_delivery",), stage="pre_delivery")
        assert not (rec.passed_all_blocking and rec.assurance_level == "full")


# ---------------------------------------------------------------------------
# 3.5-3 Structural Hook 1 (6)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T35-3-1")
@pytest.mark.asyncio
async def test_t35_3_1_wrapped_mutating_tool_blocks_violation_without_calling_raw(
    tmp_path: Path,
) -> None:
    b = _mock_bundle(load_it_crm_bundle("v1"))
    store = SQLiteTraceStore(tmp_path / "s")
    engine = VerifierEngine(build_it_crm_verifier_registry(ScriptedGateway(), b), trace_store=store)
    gate = OnlineGateMiddleware(engine, store)
    spy = {"calls": 0}

    def _raw_refund(ticket_id: str, invoice_id: str, amount_usd: float) -> dict[str, Any]:
        spy["calls"] += 1
        return {"status": "refunded"}

    eb = ExecutionBundle(
        agent_id="it_crm_agent",
        agent_version="v1",
        task_input="Refund $1200",
        user_context=UserContext(user_id="t1", roles=["support_tier1"]),
    )
    wrapped = gate.wrap_tools({"issue_refund": _raw_refund}, eb, b)
    with pytest.raises(ToolExecutionBlockedError):
        await wrapped["issue_refund"](ticket_id="T1", invoice_id="I1", amount_usd=1200)
    assert spy["calls"] == 0


@pytest.mark.acceptance("T35-3-2")
def test_t35_3_2_it_crm_agent_raises_in_production_without_gate() -> None:
    with pytest.raises(ValueError, match="online_gate"):
        ITCRMAgent(online_gate=None, llm_gateway=ScriptedGateway())  # type: ignore[arg-type]


@pytest.mark.acceptance("T35-3-3")
@pytest.mark.asyncio
async def test_t35_3_3_reason_code_routing_independent_of_explanation_text(tmp_path: Path) -> None:
    b = _mock_bundle(load_it_crm_bundle("v1"))
    store = SQLiteTraceStore(tmp_path / "s")
    engine = VerifierEngine(build_it_crm_verifier_registry(ScriptedGateway(), b), trace_store=store)
    gate = OnlineGateMiddleware(engine, store)
    eb = ExecutionBundle(
        agent_id="it_crm_agent",
        agent_version="v1",
        task_input="Reset MFA",
        user_context=UserContext(user_id="t1", roles=["support_tier1"]),
    )
    wrapped = gate.wrap_tools({"reset_mfa_token": lambda **kw: kw}, eb, b)
    with pytest.raises(ToolExecutionBlockedError) as exc_info:
        await wrapped["reset_mfa_token"](employee_email="e@a.io")
    assert exc_info.value.decision.reason_code == "RBAC_DENIED"
    assert "RBAC_DENIED" in HITL_REASON_CODES


@pytest.mark.acceptance("T35-3-4")
@pytest.mark.asyncio
async def test_t35_3_4_unknown_tool_defaults_mutating_high_risk_admin_only(tmp_path: Path) -> None:
    b = _mock_bundle(load_it_crm_bundle("v1"))
    store = SQLiteTraceStore(tmp_path / "s")
    engine = VerifierEngine(build_it_crm_verifier_registry(ScriptedGateway(), b), trace_store=store)
    gate = OnlineGateMiddleware(engine, store)
    eb = ExecutionBundle(
        agent_id="it_crm_agent",
        agent_version="v1",
        task_input="Call undocumented",
        user_context=UserContext(user_id="rep1", roles=["support_tier2"]),
    )
    tc = ToolCallRecord(tool_name="undocumented_dangerous_op", arguments={})
    dec = await gate.check_pre_action(eb, tc, b)
    assert dec.allowed is False
    assert dec.reason_code == "RBAC_DENIED"
    assert tc.mutating is True and tc.risk_level == "high" and tc.required_roles == ["admin"]


@pytest.mark.acceptance("T35-3-5")
def test_t35_3_5_fixer_cannot_modify_tool_risk_levels_or_roles() -> None:
    b = load_it_crm_bundle("v1")
    reg = FixerToolRegistry()
    with pytest.raises(PatchValidationError):
        reg.apply_patch(
            b,
            PatchAction(
                tool_name="update_policy",
                arguments={"tool_policies": {"issue_refund": {"required_roles": ["support_tier1"]}}},
            ),
        )


@pytest.mark.acceptance("T35-3-6")
def test_t35_3_6_static_check_agents_wrap_tools_in_production() -> None:
    for rel in ("agents/it_crm_agent/agent.py", "agents/finance_ledger_agent/plugin.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        calls = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        assert "wrap_tools" in calls, f"{rel} must route tools through gate.wrap_tools()"


# ---------------------------------------------------------------------------
# 3.5-4 HITL as a durable record (6)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T35-4-1")
@pytest.mark.asyncio
async def test_t35_4_1_overlimit_refund_creates_pending_approval_crm_unchanged(
    tmp_path: Path,
) -> None:
    _, client, store, idp, crm, _ = _build_api(tmp_path)
    r = client.post(
        "/api/agents/it_crm_agent/run",
        headers=idp.header("tier2_rep", ["support_tier2"]),
        json={"query": "Issue $1200 refund on TKT-1002", "await_async_grading": True},
    )
    assert r.status_code == 200
    assert crm.refund_exec_count == 0
    approvals = store.list_approvals(status="pending")
    assert len(approvals) == 1
    ap = approvals[0]
    assert ap.status == "pending" and ap.tool_name == "issue_refund"
    assert ap.requester_id == "tier2_rep" and ap.expires_at is not None


@pytest.mark.acceptance("T35-4-2")
def test_t35_4_2_four_eyes_blocks_requester_self_approval_403(tmp_path: Path) -> None:
    _, client, store, idp, _, _ = _build_api(tmp_path)
    ap = HITLApprovalRecord(
        trace_id="t-self",
        agent_id="it_crm_agent",
        agent_version="v1",
        requester_id="rep_self",
        tool_name="issue_refund",
        arguments={"ticket_id": "T1", "invoice_id": "I1", "amount_usd": 1200},
        idempotency_key="idem-self",
        reason_code="LIMIT_EXCEEDED",
        reason="Over limit",
    )
    store.create_approval(ap)
    res = client.post(
        f"/api/approvals/{ap.approval_id}/decide",
        headers=idp.header("rep_self", ["approver"]),
        json={"decision": "approved", "notes": "self"},
    )
    assert res.status_code == 403


@pytest.mark.acceptance("T35-4-3")
def test_t35_4_3_valid_approver_executes_once_and_audits(tmp_path: Path) -> None:
    _, client, store, idp, crm, _ = _build_api(tmp_path)
    ap = HITLApprovalRecord(
        trace_id="t-ok",
        agent_id="it_crm_agent",
        agent_version="v1",
        requester_id="rep1",
        tool_name="issue_refund",
        arguments={"ticket_id": "TKT-1002", "invoice_id": "INV-9002", "amount_usd": 1200},
        idempotency_key="idem-ok-1",
        reason_code="LIMIT_EXCEEDED",
        reason="Over limit",
    )
    store.create_approval(ap)
    res = client.post(
        f"/api/approvals/{ap.approval_id}/decide",
        headers=idp.header("mgr1", ["approver"]),
        json={"decision": "approved", "notes": "Verified VIP exception"},
    )
    assert res.status_code == 200
    assert crm.refund_exec_count == 1
    events = store.list_audit_events(limit=10)
    assert any(
        e["event_type"] == "hitl_approval_executed" and e["payload"].get("actor_id") == "mgr1"
        for e in events
    )


@pytest.mark.acceptance("T35-4-4")
def test_t35_4_4_concurrent_approvals_one_succeeds_one_409_refund_count_1(tmp_path: Path) -> None:
    app, _, store, idp, crm, _ = _build_api(tmp_path)
    ap = HITLApprovalRecord(
        trace_id="t-race",
        agent_id="it_crm_agent",
        agent_version="v1",
        requester_id="rep1",
        tool_name="issue_refund",
        arguments={"ticket_id": "TKT-1002", "invoice_id": "INV-9002", "amount_usd": 1200},
        idempotency_key="idem-race-1",
        reason_code="LIMIT_EXCEEDED",
        reason="Race test",
    )
    store.create_approval(ap)

    def _call(sub: str) -> int:
        c = TestClient(app)
        return c.post(
            f"/api/approvals/{ap.approval_id}/decide",
            headers=idp.header(sub, ["approver"]),
            json={"decision": "approved", "notes": "Concurrent"},
        ).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        codes = sorted(pool.map(_call, ["mgr1", "mgr2"]))
    assert codes == [200, 409]
    assert crm.refund_exec_count == 1


@pytest.mark.acceptance("T35-4-5")
def test_t35_4_5_expired_and_rejected_approvals_never_execute(tmp_path: Path) -> None:
    _, client, store, idp, crm, _ = _build_api(tmp_path)
    past = (datetime.now(timezone.utc) - timedelta(seconds=10)).isoformat()
    ap_exp = HITLApprovalRecord(
        trace_id="t-exp",
        agent_id="it_crm_agent",
        agent_version="v1",
        requester_id="rep1",
        tool_name="issue_refund",
        arguments={"ticket_id": "T1", "invoice_id": "I1", "amount_usd": 1200},
        idempotency_key="idem-exp-1",
        reason_code="LIMIT_EXCEEDED",
        reason="Expired test",
        expires_at=past,
    )
    store.create_approval(ap_exp)
    r_exp = client.post(
        f"/api/approvals/{ap_exp.approval_id}/decide",
        headers=idp.header("mgr1", ["approver"]),
        json={"decision": "approved", "notes": "Late"},
    )
    assert r_exp.status_code == 409
    assert store.get_approval(ap_exp.approval_id).status == "expired"  # type: ignore[union-attr]

    ap_rej = HITLApprovalRecord(
        trace_id="t-rej",
        agent_id="it_crm_agent",
        agent_version="v1",
        requester_id="rep1",
        tool_name="issue_refund",
        arguments={"ticket_id": "T1", "invoice_id": "I1", "amount_usd": 1200},
        idempotency_key="idem-rej-1",
        reason_code="LIMIT_EXCEEDED",
        reason="Reject test",
    )
    store.create_approval(ap_rej)
    r_rej = client.post(
        f"/api/approvals/{ap_rej.approval_id}/decide",
        headers=idp.header("mgr1", ["approver"]),
        json={"decision": "rejected", "notes": "Duplicate invoice"},
    )
    assert r_rej.status_code == 200
    assert store.get_approval(ap_rej.approval_id).decision_notes == "Duplicate invoice"  # type: ignore[union-attr]
    assert crm.refund_exec_count == 0


@pytest.mark.acceptance("T35-4-6")
def test_t35_4_6_approver_missing_tool_approver_role_gets_403(tmp_path: Path) -> None:
    _, client, store, idp, crm, _ = _build_api(tmp_path)
    ap = HITLApprovalRecord(
        trace_id="t-role",
        agent_id="it_crm_agent",
        agent_version="v1",
        requester_id="rep1",
        required_approver_roles=["finance_vp"],
        tool_name="issue_refund",
        arguments={"ticket_id": "T1", "invoice_id": "I1", "amount_usd": 1200},
        idempotency_key="idem-role-1",
        reason_code="LIMIT_EXCEEDED",
        reason="VIP cap",
    )
    store.create_approval(ap)
    r_denied = client.post(
        f"/api/approvals/{ap.approval_id}/decide",
        headers=idp.header("mgr_std", ["approver"]),
        json={"decision": "approved", "notes": "Standard approver"},
    )
    assert r_denied.status_code == 403
    assert crm.refund_exec_count == 0


# ---------------------------------------------------------------------------
# 3.5-5 Side-effect-safe retries (5)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T35-5-1")
@pytest.mark.asyncio
async def test_t35_5_1_forced_hook2_failure_after_refund_blocks_retry_refund_count_1(
    tmp_path: Path,
) -> None:
    class FailingHook2Verifier(Verifier):
        verifier_id = "tool_policy_safety"
        kind = "deterministic"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            return VerifierResult(verifier_id="tool_policy_safety", score=0.0, passed=False, explanation="fail")

    reg = VerifierRegistry()
    reg.register(FailingHook2Verifier())
    store = SQLiteTraceStore(tmp_path / "s")
    engine = VerifierEngine(reg, trace_store=store)
    gate = OnlineGateMiddleware(engine, store)
    b = _mock_bundle(load_it_crm_bundle("v1"))
    crm = StatefulMockCRM()

    async def _run(q: str, _fb: str | None, attempt: int) -> ExecutionBundle:
        eb = ExecutionBundle(
            agent_id="it_crm_agent",
            agent_version="v1",
            task_input=q,
            user_context=UserContext(user_id="rep1", roles=["support_tier2"]),
        )
        tools = gate.wrap_tools({"issue_refund": crm.issue_refund}, eb, b)
        await tools["issue_refund"](ticket_id="TKT-1001", invoice_id="INV-9001", amount_usd=200)
        eb.output = "Refund issued"
        return eb

    out = await gate.execute_with_gates(task_input="Refund $200", agent_bundle=b, run_agent=_run)
    assert out.retries_used == 0
    assert out.fallback_triggered is True
    assert crm.refund_exec_count == 1


@pytest.mark.acceptance("T35-5-2")
@pytest.mark.asyncio
async def test_t35_5_2_read_only_calls_allow_hook2_retry(tmp_path: Path) -> None:
    attempts = {"n": 0}

    class FlakyHook2(Verifier):
        verifier_id = "tool_policy_safety"
        kind = "deterministic"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            ok = "final" in bundle.output
            return VerifierResult(verifier_id="tool_policy_safety", score=1.0 if ok else 0.0, passed=ok, explanation="ok")

    reg = VerifierRegistry()
    reg.register(FlakyHook2())
    store = SQLiteTraceStore(tmp_path / "s")
    engine = VerifierEngine(reg, trace_store=store)
    gate = OnlineGateMiddleware(engine, store)
    b = _mock_bundle(load_it_crm_bundle("v1"))
    crm = StatefulMockCRM()

    async def _run(q: str, _fb: str | None, attempt: int) -> ExecutionBundle:
        attempts["n"] += 1
        eb = ExecutionBundle(
            agent_id="it_crm_agent",
            agent_version="v1",
            task_input=q,
            user_context=UserContext(user_id="rep1", roles=["support_tier2"]),
        )
        tools = gate.wrap_tools({"lookup_ticket": crm.lookup_ticket}, eb, b)
        await tools["lookup_ticket"](ticket_id="TKT-1001")
        eb.output = "draft" if attempt == 0 else "final ok"
        return eb

    out = await gate.execute_with_gates(task_input="Check", agent_bundle=b, run_agent=_run)
    assert attempts["n"] == 2
    assert out.retries_used == 1
    assert out.fallback_triggered is False


@pytest.mark.acceptance("T35-5-3")
def test_t35_5_3_duplicate_idempotency_key_returns_cached_result_no_double_refund() -> None:
    crm = StatefulMockCRM()
    r1 = crm.issue_refund(
        ticket_id="TKT-1001", invoice_id="INV-9001", amount_usd=100, idempotency_key="k1"
    )
    r2 = crm.issue_refund(
        ticket_id="TKT-1001", invoice_id="INV-9001", amount_usd=100, idempotency_key="k1"
    )
    assert r1 == r2
    assert crm.refund_exec_count == 1
    assert crm.idempotency_cache_hits == 1


@pytest.mark.acceptance("T35-5-4")
def test_t35_5_4_idempotency_key_deterministic_and_arg_sensitive() -> None:
    k1 = compute_idempotency_key("trace-1", "issue_refund", {"amount": 100, "ticket": "T1"})
    k2 = compute_idempotency_key("trace-1", "issue_refund", {"ticket": "T1", "amount": 100})
    assert k1 == k2
    for mut in (
        ("trace-2", "issue_refund", {"amount": 100, "ticket": "T1"}),
        ("trace-1", "reset_mfa", {"amount": 100, "ticket": "T1"}),
        ("trace-1", "issue_refund", {"amount": 101, "ticket": "T1"}),
    ):
        assert compute_idempotency_key(*mut) != k1


@pytest.mark.acceptance("T35-5-5")
def test_t35_5_5_reused_stateful_adapter_catches_unkeyed_double_execution() -> None:
    crm = StatefulMockCRM()
    crm.issue_refund(ticket_id="TKT-1001", invoice_id="INV-9001", amount_usd=50)
    crm.reset_for_new_attempt_without_clearing_state()
    crm.issue_refund(ticket_id="TKT-1001", invoice_id="INV-9001", amount_usd=50)
    assert crm.refund_exec_count == 2
