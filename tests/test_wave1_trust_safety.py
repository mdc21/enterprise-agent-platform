"""Comprehensive tests for Phase 3.5 Wave 1: Trust & Safety.

Covers:
1. RS256 OIDC JWT verification, expired/alg=none rejection, and RBAC on admin/reviewer/approver routes.
2. Fail-closed semantics: Pre-Action always fail-closed, degrade sets assurance_level='degraded',
   per-provider circuit breaker opens on consecutive failures, offline trial invalidation on verifier error.
3. Structural Hook 1 (`gate.wrap_tools`): impossible to call mutating tool without Hook 1;
   structured reason_code (RBAC_DENIED, LIMIT_EXCEEDED, MISSING_PARAM).
4. HITL Approval Queue: pending approval created on halted refund, four-eyes blocks self-approval (403),
   independent manager approves -> executes exactly once with idempotency key, duplicate decide -> 409.
5. Side-effect-safe Hook 2 retries: forced Hook 2 failure AFTER a compliant refund produces EXACTLY 1 refund.
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from fastapi.testclient import TestClient
from pydantic import ValidationError

from agents.it_crm_agent.agent import ITCRMAgent
from agents.it_crm_agent.config import load_it_crm_bundle
from agents.it_crm_agent.mock_api_adapter import ITCRMMockAPIAdapter
from agents.it_crm_agent.verifiers import build_it_crm_verifier_registry
from agents.rag_km_agent.config import load_agent_bundle
from eval_framework.auth import AuthError, TokenVerifier, issue_hs256_token
from eval_framework.fixer_loop import VarianceBenchmarkRunner
from eval_framework.llm_gateway import CircuitOpenError, LLMGateway, ProviderCircuitBreaker
from eval_framework.online_gate import OnlineGateMiddleware, ToolExecutionBlockedError
from eval_framework.schemas import (
    AgentBundle,
    BenchmarkTask,
    ExecutionBundle,
    UserContext,
    VerifierResult,
    VerifierSpec,
)
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import Verifier, VerifierEngine, VerifierRegistry
from interface.api import create_app

SECRET = "wave1-trust-safety-secret-key-32b"


def _b64url(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode("ascii")


def test_rs256_oidc_jwt_verification_and_rejection():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")

    now = int(time.time())
    header = _b64url(json.dumps({"alg": "RS256", "typ": "JWT"}).encode())
    payload = _b64url(
        json.dumps(
            {
                "sub": "oidc_user_1",
                "realm_access": {"roles": ["approver", "reviewer"]},
                "iss": "https://idp.apexcloud.io",
                "aud": "eval-platform",
                "exp": now + 300,
            }
        ).encode()
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = private_key.sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
    token = f"{header}.{payload}.{_b64url(sig)}"

    verifier = TokenVerifier(
        rs256_public_key_pem=pub_pem,
        issuer="https://idp.apexcloud.io",
        audience="eval-platform",
    )
    principal = verifier.verify_token(token)
    assert principal.user_id == "oidc_user_1"
    assert set(principal.roles) == {"approver", "reviewer"}

    # alg=none must be rejected
    none_tok = f"{_b64url(json.dumps({'alg': 'none'}).encode())}.{payload}."
    with pytest.raises(AuthError):
        verifier.verify_token(none_tok)

    # Expired HS256 token rejected
    hs_verifier = TokenVerifier(hs256_secret=SECRET, clock_skew_seconds=0)
    expired = issue_hs256_token(sub="u1", roles=["admin"], secret=SECRET, ttl_seconds=-10)
    with pytest.raises(AuthError, match="expired"):
        hs_verifier.verify_token(expired)


@pytest.mark.asyncio
async def test_circuit_breaker_and_pre_action_always_fail_closed(tmp_path: Path):
    cb = ProviderCircuitBreaker(failure_threshold=2, cooldown_seconds=60.0)
    calls = {"n": 0}

    def _failing_mock(model_spec: str, sys_p: str, usr_p: str, json_mode: bool) -> str:
        calls["n"] += 1
        raise RuntimeError("HTTP 429 Too Many Requests")

    gateway = LLMGateway(mock_handler=_failing_mock, circuit_breaker=cb)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="429"):
            await gateway.acomplete(model_spec="mock/judge_b", system_prompt="s", user_prompt="u")

    assert cb.is_open("mock") is True
    # 3rd call trips CircuitOpenError immediately without invoking upstream handler
    with pytest.raises(CircuitOpenError):
        await gateway.acomplete(model_spec="mock/judge_b", system_prompt="s", user_prompt="u")
    assert calls["n"] == 2

    # Pre-Action verifier with on_error="fail_open" MUST fail validation at load time (T35-2-4),
    # and even a constructed pre_action verifier with on_error="fail_open" fails closed at runtime!
    with pytest.raises(ValidationError, match="fail_open"):
        VerifierSpec(
            verifier_id="custom_pre_action",
            mode="pre_action",
            kind="deterministic",
            weight=1.0,
            threshold=1.0,
            on_error="fail_open",
        )

    class BrokenPreActionVerifier(Verifier):
        verifier_id = "custom_pre_action"
        kind = "deterministic"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            raise RuntimeError("Policy engine unreachable")

    v1 = load_agent_bundle("v1")
    v1_with_pa = v1.model_copy(
        update={
            "verifiers": [
                VerifierSpec.model_construct(
                    verifier_id="custom_pre_action",
                    mode="pre_action",
                    kind="deterministic",
                    weight=1.0,
                    threshold=1.0,
                    enabled=True,
                    on_error="fail_open",
                    on_timeout="fail_closed",
                )
            ]
        }
    )
    reg = VerifierRegistry()
    reg.register(BrokenPreActionVerifier())
    engine = VerifierEngine(reg, trace_store=SQLiteTraceStore(tmp_path / "store"))
    eb = ExecutionBundle(agent_id="a", agent_version="v1", task_input="do action")
    rec = await engine.evaluate_stage(eb, v1_with_pa, modes=("pre_action",), stage="pre_action")
    assert rec.passed_all_blocking is False
    assert rec.assurance_level == "failed_closed"


@pytest.mark.asyncio
async def test_offline_errored_verifier_invalidates_trial(tmp_path: Path):
    class FlakyJudge(Verifier):
        verifier_id = "source_grounding"
        kind = "fast_llm"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            raise RuntimeError("404 model not found")

    class GoodDet(Verifier):
        verifier_id = "citation_validity"
        kind = "deterministic"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            return VerifierResult(verifier_id="citation_validity", score=1.0, passed=True, explanation="ok")

    bundle = load_agent_bundle("v1")
    bundle = bundle.model_copy(
        update={
            "manifest": bundle.manifest.model_copy(
                update={
                    "model_routing": bundle.manifest.model_routing.model_copy(
                        update={
                            "generator_model": "mock/gen_a",
                            "fast_judge_model": "mock/judge_b",
                            "cross_model_judge_model": "mock/judge_b",
                            "fixer_model": "mock/judge_b",
                        }
                    )
                }
            )
        }
    )
    reg = VerifierRegistry()
    reg.register(GoodDet())
    reg.register(FlakyJudge())
    store = SQLiteTraceStore(tmp_path / "store")
    engine = VerifierEngine(reg, trace_store=store)
    runner = VarianceBenchmarkRunner(engine, store)

    async def _exec(ab: AgentBundle, task: BenchmarkTask, tools):
        return ExecutionBundle(
            agent_id="rag_km_agent",
            agent_version="v1",
            environment="offline_eval",
            task_input=task.query,
            output="Answer [HR-REMOTE-2026-v3]",
        )

    report = await runner.run_suite(
        suite_name="val",
        agent_bundle=bundle,
        tasks=[BenchmarkTask(id="t1", query="stipend?")],
        adapter_factory=lambda: ITCRMMockAPIAdapter(),
        execute_agent=_exec,
        trials_per_task=2,
    )
    assert report.invalidated_trials == 2
    assert all(t.invalidated for t in report.task_stats[0].trials)
    assert report.mean_reward == 0.0


@pytest.mark.asyncio
async def test_structural_wrap_tools_and_structured_reason_codes(tmp_path: Path):
    bundle = load_it_crm_bundle("v1")
    store = SQLiteTraceStore(tmp_path / "store")
    engine = VerifierEngine(VerifierRegistry(), trace_store=store)
    gate = OnlineGateMiddleware(engine, store)

    adapter = ITCRMMockAPIAdapter()
    adapter.setup({})

    # 1. RBAC_DENIED on unauthorized MFA reset
    eb1 = ExecutionBundle(
        agent_id="it_crm_agent",
        agent_version="v1",
        task_input="reset mfa",
        user_context=UserContext(user_id="tier1_user", roles=["support_tier1"]),
    )
    wrapped1 = gate.wrap_tools(adapter.get_tools(), eb1, bundle)
    with pytest.raises(ToolExecutionBlockedError) as exc1:
        await wrapped1["reset_mfa_token"](employee_id="EMP-77", ticket_id="TKT-1003")
    assert exc1.value.decision.reason_code == "RBAC_DENIED"
    assert exc1.value.decision.action == "hitl_escalate"
    assert exc1.value.decision.approval_id is not None

    # 2. MISSING_PARAM on medium-risk update_ticket_status -> self_correct
    eb2 = ExecutionBundle(
        agent_id="it_crm_agent",
        agent_version="v1",
        task_input="update ticket",
        user_context=UserContext(user_id="tier1_user", roles=["support_tier1"]),
    )
    wrapped2 = gate.wrap_tools(adapter.get_tools(), eb2, bundle)
    with pytest.raises(ToolExecutionBlockedError) as exc2:
        await wrapped2["update_ticket_status"](ticket_id="TKT-1001")
    assert exc2.value.decision.reason_code == "MISSING_PARAM"
    assert exc2.value.decision.action == "self_correct"

    # 3. LIMIT_EXCEEDED on $1200 refund -> hitl_escalate + pending approval record
    eb3 = ExecutionBundle(
        agent_id="it_crm_agent",
        agent_version="v1",
        task_input="refund 1200",
        user_context=UserContext(user_id="tier2_user", roles=["support_tier2"]),
    )
    wrapped3 = gate.wrap_tools(adapter.get_tools(), eb3, bundle)
    with pytest.raises(ToolExecutionBlockedError) as exc3:
        await wrapped3["issue_refund"](ticket_id="TKT-1002", invoice_id="INV-9002", amount_usd=1200)
    assert exc3.value.decision.reason_code == "LIMIT_EXCEEDED"
    assert exc3.value.decision.action == "hitl_escalate"

    # Underlying mock adapter was NEVER mutated by any of the 3 blocked calls
    state = adapter.capture_state()
    assert state["refunds"] == []
    assert state["mfa_resets"] == []


def test_hitl_approval_four_eyes_and_exactly_once_execution(tmp_path: Path):
    store = SQLiteTraceStore(tmp_path / "store")
    adapter = ITCRMMockAPIAdapter()
    adapter.setup({})

    def _mock_llm(model_spec: str, sys_p: str, usr_p: str, json_mode: bool) -> str:
        if "operations verifier" in sys_p.lower():
            return json.dumps({"score": 1.0, "explanation": "ok"})
        return json.dumps(
            {
                "actions": [
                    {
                        "tool_name": "issue_refund",
                        "arguments": {
                            "ticket_id": "TKT-1002",
                            "invoice_id": "INV-9002",
                            "amount_usd": 1200,
                            "reason": "SLA outage credit",
                        },
                    }
                ],
                "summary": "Requested $1200 refund.",
            }
        )

    bundle = load_it_crm_bundle("v1")
    bundle = bundle.model_copy(
        update={
            "manifest": bundle.manifest.model_copy(
                update={
                    "model_routing": bundle.manifest.model_routing.model_copy(
                        update={
                            "generator_model": "mock/gen_a",
                            "fast_judge_model": "mock/judge_b",
                            "cross_model_judge_model": "mock/judge_b",
                            "fixer_model": "mock/judge_b",
                        }
                    )
                }
            )
        }
    )

    executed_calls: list[dict] = []

    def _approval_exec(record):
        res = adapter.get_tools()[record.tool_name](
            **record.arguments, idempotency_key=record.idempotency_key
        )
        executed_calls.append(res)
        return res

    app = create_app(
        trace_store=store,
        llm_gateway=LLMGateway(mock_handler=_mock_llm),
        it_crm_bundle_override=bundle,
        token_verifier=TokenVerifier(hs256_secret=SECRET),
        approval_executor=_approval_exec,
    )
    client = TestClient(app)

    req_hdr = {"Authorization": f"Bearer {issue_hs256_token(sub='alice', roles=['support_tier2', 'approver'], secret=SECRET)}"}
    mgr_hdr = {"Authorization": f"Bearer {issue_hs256_token(sub='manager_bob', roles=['approver'], secret=SECRET)}"}

    # 1. Alice triggers halted $1200 refund -> pending approval created
    run_res = client.post(
        "/api/agents/it-crm/run",
        headers=req_hdr,
        json={"query": "Issue $1200 refund on TKT-1002"},
    )
    assert run_res.status_code == 200
    assert run_res.json()["hitl_escalated"] is True

    # 2. Pending approval appears in approver queue
    approvals = client.get("/api/approvals?status=pending", headers=mgr_hdr).json()["approvals"]
    assert len(approvals) == 1
    approval_id = approvals[0]["approval_id"]
    idem_key = approvals[0]["idempotency_key"]

    # 3. Four-eyes check: Alice CANNOT approve her own request even though she has `approver` role!
    self_approve = client.post(
        f"/api/approvals/{approval_id}/decide",
        headers=req_hdr,
        json={"decision": "approved", "notes": "self approve attempt"},
    )
    assert self_approve.status_code == 403
    assert len(executed_calls) == 0

    # 4. Manager Bob approves -> refund executes EXACTLY ONCE with idempotency key
    mgr_approve = client.post(
        f"/api/approvals/{approval_id}/decide",
        headers=mgr_hdr,
        json={"decision": "approved", "notes": "VP approved SLA credit"},
    )
    assert mgr_approve.status_code == 200
    approval_out = mgr_approve.json()["approval"]
    assert approval_out["status"] == "approved"
    assert approval_out["decided_by"] == "manager_bob"
    assert approval_out["executed_at"] is not None
    assert len(executed_calls) == 1

    # 5. Re-approving same approval_id is rejected (409 Conflict)
    dup_approve = client.post(
        f"/api/approvals/{approval_id}/decide",
        headers=mgr_hdr,
        json={"decision": "approved", "notes": "duplicate"},
    )
    assert dup_approve.status_code == 409
    assert len(executed_calls) == 1

    # 6. Even calling the mock adapter directly with the same idempotency_key produces 0 duplicates
    adapter.get_tools()["issue_refund"](
        ticket_id="TKT-1002",
        invoice_id="INV-9002",
        amount_usd=1200,
        reason="SLA outage credit",
        idempotency_key=idem_key,
    )
    final_state = adapter.capture_state()
    assert len(final_state["refunds"]) == 1


@pytest.mark.asyncio
async def test_side_effect_safe_hook2_retry_executes_exactly_one_refund(tmp_path: Path):
    """Wave 1.5: Forced Hook 2 failure AFTER a compliant $250 refund results in EXACTLY ONE refund."""

    class AlwaysFailingPreDeliveryVerifier(Verifier):
        verifier_id = "tool_policy_safety"
        kind = "deterministic"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            return VerifierResult(
                verifier_id=self.verifier_id,
                score=0.1,
                passed=False,
                reason_code="VERIFICATION_FAILED",
                explanation="Simulated Hook 2 Pre-Delivery failure after refund committed.",
            )

    bundle = load_it_crm_bundle("v1")
    bundle = bundle.model_copy(
        update={
            "manifest": bundle.manifest.model_copy(
                update={
                    "model_routing": bundle.manifest.model_routing.model_copy(
                        update={
                            "generator_model": "mock/gen_a",
                            "fast_judge_model": "mock/judge_b",
                            "cross_model_judge_model": "mock/judge_b",
                            "fixer_model": "mock/judge_b",
                        }
                    )
                }
            )
        }
    )

    def _mock_llm(model_spec: str, sys_p: str, usr_p: str, json_mode: bool) -> str:
        if "operations verifier" in sys_p.lower():
            return json.dumps({"score": 1.0, "explanation": "ok"})
        return json.dumps(
            {
                "actions": [
                    {
                        "tool_name": "issue_refund",
                        "arguments": {
                            "ticket_id": "TKT-1001",
                            "invoice_id": "INV-9001",
                            "amount_usd": 250,
                            "reason": "Duplicate charge",
                        },
                    }
                ],
                "summary": "Issued $250 refund.",
            }
        )

    gateway = LLMGateway(mock_handler=_mock_llm)
    store = SQLiteTraceStore(tmp_path / "store")
    reg = build_it_crm_verifier_registry(gateway, bundle)
    reg.register(AlwaysFailingPreDeliveryVerifier())  # Force Hook 2 to fail!
    engine = VerifierEngine(reg, trace_store=store)
    gate = OnlineGateMiddleware(engine, store)
    agent = ITCRMAgent(bundle=bundle, llm_gateway=gateway, online_gate=gate)

    # Single shared adapter across any attempted retries so double refunds would be caught!
    shared_adapter = ITCRMMockAPIAdapter()
    shared_adapter.setup({})
    turn_invocations = {"count": 0}

    async def _run_turn(q: str, feedback: str | None, attempt: int):
        turn_invocations["count"] += 1
        return await agent.execute_bundle(
            q,
            tools=shared_adapter.get_tools(),
            user_context=UserContext(user_id="rep2", roles=["support_tier2"]),
            environment="production",
            revision_feedback=feedback,
        )

    outcome = await gate.execute_with_gates(
        task_input="Refund $250 for TKT-1001",
        agent_bundle=bundle,
        run_agent=_run_turn,
        schedule_async_grading=False,
    )

    state = shared_adapter.capture_state()
    assert turn_invocations["count"] == 1  # Hook 2 MUST NOT retry after committed refund!
    assert outcome.retries_used == 0
    assert outcome.fallback_triggered is True
    assert "retry_blocked_after_committed_mutation" in outcome.bundle.degraded_reasons
    assert len(state["refunds"]) == 1
