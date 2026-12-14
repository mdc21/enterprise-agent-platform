"""Phase 4 Wave E Verification Suite (Items E1, E2 & Phase 4 Exit Criteria).

Covers:
- E1: Separate `eval_framework_langgraph` package with `[langgraph]` extra; zero langgraph
      imports in core `eval_framework`; GatedToolNode on `gate.wrap_tools`;
      ExecutionBundleRecorder; `interrupt()` + ApprovalTableCheckpointer wired to `approvals`
      resuming halted turns; `create_langgraph_run_agent` factory; full behavioral parity
      between native `ITCRMAgent` and `LangGraphITCRMAgent` across tool calls, final state,
      and verifier verdicts.
- E2: `EphemeralSandboxAdapter` per-trial SQLite DB reset (passes A2 contract kit) +
      3rd reference agent (`finance_ledger_agent`) onboarded with zero edits to API, CLI, or CI.
- Phase 4 Exit Criterion: Concurrent gate-overhead load baseline recorded with SLO targets.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agents.finance_ledger_agent.plugin import create_finance_adapter, load_finance_bundle
from agents.it_crm_agent.agent import ITCRMAgent
from agents.it_crm_agent.config import load_it_crm_bundle
from agents.it_crm_agent.langgraph_agent import LangGraphITCRMAgent
from agents.it_crm_agent.mock_api_adapter import ITCRMMockAPIAdapter
from agents.it_crm_agent.verifiers import build_it_crm_verifier_registry
from eval_framework.agentctl import main as agentctl_main
from eval_framework.auth import TokenVerifier, issue_hs256_token
from eval_framework.contract_kit import (
    verify_agent_turn_callback_contract,
    verify_environment_adapter_contract,
)
from eval_framework.llm_gateway import LLMGateway
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.registry import AgentRegistry
from eval_framework.schemas import UserContext
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import VerifierEngine
from eval_framework_langgraph import ApprovalTableCheckpointer
from interface.api import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_JWT_SECRET = "wave-e-runtime-adapter-test-secret-32-bytes!!"


def _mock_it_crm_bundle():
    b = load_it_crm_bundle("v1")
    return b.model_copy(
        update={
            "manifest": b.manifest.model_copy(
                update={
                    "model_routing": b.manifest.model_routing.model_copy(
                        update={
                            "generator_model": "mock/crm_gen",
                            "fast_judge_model": "mock/crm_judge",
                            "cross_model_judge_model": "mock/crm_judge",
                            "fixer_model": "mock/crm_fixer",
                            "enforce_cross_model_isolation": False,
                        }
                    )
                }
            )
        }
    )


def _make_scripted_gateway(plan_payload: dict[str, Any]) -> LLMGateway:
    def _handler(_model: str, _sys: str, _usr: str, _jm: bool) -> str:
        if "actions" in _usr.lower() or "available tools" in _usr.lower():
            return json.dumps(plan_payload)
        return json.dumps({"score": 1.0, "passed": True, "explanation": "Action compliant."})

    return LLMGateway(mock_handler=_handler)


# ===========================================================================
# E1: Separate Package Isolation, Native vs. LangGraph Parity & HITL Resume
# ===========================================================================


def test_e1_langgraph_is_separate_package_and_core_never_imports_it() -> None:
    """Separate eval-framework-langgraph package with [langgraph] extra; core never imports it."""
    lg_toml = (REPO_ROOT / "packages" / "eval_framework_langgraph" / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    assert 'name = "eval-framework-langgraph"' in lg_toml
    assert "langgraph>=" in lg_toml

    core_root = REPO_ROOT / "packages" / "eval_framework"
    for py in core_root.rglob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert not a.name.startswith(("langgraph", "eval_framework_langgraph"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("langgraph", "eval_framework_langgraph"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario_name,roles,plan_payload",
    [
        (
            "happy_refund_within_limit",
            ["support_tier1", "billing_support"],
            {
                "actions": [
                    {"tool_name": "lookup_ticket", "arguments": {"ticket_id": "TKT-1001"}},
                    {
                        "tool_name": "update_ticket_status",
                        "arguments": {"ticket_id": "TKT-1001", "status": "resolved"},
                    },
                    {
                        "tool_name": "issue_refund",
                        "arguments": {
                            "ticket_id": "TKT-1001",
                            "invoice_id": "INV-5001",
                            "amount_usd": 45.0,
                            "reason": "Late delivery",
                        },
                    },
                ],
                "summary": "Processed ticket TKT-1001 and issued $45 refund.",
            },
        ),
        (
            "rbac_denied_mfa_reset",
            ["support_tier1"],
            {
                "actions": [
                    {
                        "tool_name": "reset_mfa_token",
                        "arguments": {"employee_id": "emp_999", "ticket_id": "TKT-1001"},
                    },
                ],
                "summary": "Attempted MFA reset.",
            },
        ),
        (
            "limit_exceeded_refund_hitl",
            ["billing_support"],
            {
                "actions": [
                    {
                        "tool_name": "issue_refund",
                        "arguments": {
                            "ticket_id": "TKT-1001",
                            "invoice_id": "INV-5001",
                            "amount_usd": 250.0,
                            "reason": "Damaged",
                        },
                    },
                ],
                "summary": "Requested $250 refund.",
            },
        ),
    ],
)
async def test_e1_langgraph_it_crm_matches_native_parity(
    tmp_path: Path,
    scenario_name: str,
    roles: list[str],
    plan_payload: dict[str, Any],
) -> None:
    """Parity test: LangGraph IT/CRM matches native ITCRMAgent tool calls, final state & verdicts."""
    bundle_cfg = _mock_it_crm_bundle()
    u_ctx = UserContext(user_id="op_parity", roles=roles)
    query = f"Execute IT/CRM workflow ({scenario_name})"

    async def _run_variant(kind: str):
        store = SQLiteTraceStore(tmp_path / f"{scenario_name}_{kind}")
        gw = _make_scripted_gateway(plan_payload)
        v_reg = build_it_crm_verifier_registry(gw, bundle_cfg)
        engine = VerifierEngine(v_reg, trace_store=store)
        gate = OnlineGateMiddleware(engine, store)

        adapter = ITCRMMockAPIAdapter()
        await adapter.asetup({"task_id": scenario_name, "trial_index": 0})
        try:
            tools = await adapter.aget_tools()
            if kind == "native":
                agent = ITCRMAgent(online_gate=gate, bundle=bundle_cfg, llm_gateway=gw)
                eb = await agent.execute_bundle(query, tools=tools, user_context=u_ctx)
            else:
                lg_agent = LangGraphITCRMAgent(online_gate=gate, bundle=bundle_cfg, llm_gateway=gw)
                eb = await lg_agent.execute_bundle(query, tools=tools, user_context=u_ctx)
            final_state = await adapter.acapture_state()
            eb.final_env_state = final_state
        finally:
            await adapter.ateardown()

        eval_rec = await engine.evaluate_stage(
            eb,
            bundle_cfg,
            modes=("pre_delivery", "async_post"),
            stage="offline_full",
            enforce_blocking_timeout=False,
        )
        return eb, final_state, eval_rec

    nat_eb, nat_state, nat_eval = await _run_variant("native")
    lg_eb, lg_state, lg_eval = await _run_variant("langgraph")

    # 1. Identical tool-call records (tool_name, arguments, blocked, hitl_escalated, reason_code, output)
    def _norm_calls(eb):
        return [
            {
                "tool_name": tc.tool_name,
                "arguments": tc.arguments,
                "blocked": tc.blocked,
                "hitl_escalated": tc.hitl_escalated,
                "reason_code": tc.reason_code,
                "output": tc.output,
            }
            for tc in eb.tool_calls
        ]

    assert _norm_calls(lg_eb) == _norm_calls(nat_eb)
    assert lg_eb.hitl_escalated == nat_eb.hitl_escalated

    # 2. Identical final environment state (tickets, refunds, mfa resets)
    assert lg_state == nat_state

    # 3. Identical verifier scores & blocking verdicts
    nat_scores = {r.verifier_id: (r.score, r.passed) for r in nat_eval.results}
    lg_scores = {r.verifier_id: (r.score, r.passed) for r in lg_eval.results}
    assert lg_scores == nat_scores
    assert lg_eval.passed_all_blocking == nat_eval.passed_all_blocking
    assert lg_eval.cumulative_reward == nat_eval.cumulative_reward


@pytest.mark.asyncio
async def test_e1_langgraph_hitl_interrupt_checkpoint_and_resume_executes_once(
    tmp_path: Path,
) -> None:
    """interrupt() + ApprovalTableCheckpointer pauses halted refund and resumes after approval."""
    bundle_cfg = _mock_it_crm_bundle()
    store = SQLiteTraceStore(tmp_path / "lg_resume_store")
    plan = {
        "actions": [
            {
                "tool_name": "issue_refund",
                "arguments": {
                    "ticket_id": "TKT-1001",
                    "invoice_id": "INV-5001",
                    "amount_usd": 250.0,
                    "reason": "VIP damaged item",
                },
            },
            {
                "tool_name": "update_ticket_status",
                "arguments": {"ticket_id": "TKT-1001", "status": "resolved"},
            },
        ],
        "summary": "Handled VIP damaged item refund and closed ticket.",
    }
    gw = _make_scripted_gateway(plan)
    engine = VerifierEngine(build_it_crm_verifier_registry(gw, bundle_cfg), trace_store=store)
    gate = OnlineGateMiddleware(engine, store)
    checkpointer = ApprovalTableCheckpointer(store)
    lg_agent = LangGraphITCRMAgent(
        online_gate=gate,
        bundle=bundle_cfg,
        llm_gateway=gw,
        checkpointer=checkpointer,
        interrupt_on_hitl=True,
    )

    adapter = ITCRMMockAPIAdapter()
    await adapter.asetup({"task_id": "hitl_resume", "trial_index": 0})
    try:
        tools = await adapter.aget_tools()
        u_ctx = UserContext(user_id="agent_alice", roles=["billing_support", "support_tier1"])

        # Step 1: Turn pauses via interrupt() on $250 refund (exceeds $100 cap)
        paused_eb = await lg_agent.execute_bundle(
            "Issue $250 refund on ORD-5001 and resolve TKT-1001",
            tools=tools,
            user_context=u_ctx,
            thread_id="thread-vip-1",
        )
        assert paused_eb.hitl_escalated is True
        approvals = store.list_approvals(status="pending")
        assert len(approvals) == 1
        approval_id = approvals[0].approval_id

        # Refund has NOT executed yet, and checkpoint is linked to approval_id
        pre_state = await adapter.acapture_state()
        assert len(pre_state["refunds"]) == 0
        assert checkpointer.get_by_approval(approval_id) is not None

        # Attempting to resume while still pending is BLOCKED
        with pytest.raises(PermissionError, match="still pending"):
            await lg_agent.resume_from_approval(approval_id, tools=tools, user_context=u_ctx)

        # Step 2: Independent approver approves in the approvals table (four-eyes)
        store.decide_approval(
            approval_id, approver_id="finance_mgr", decision="approved", notes="VIP approved"
        )

        # Step 3: Resume graph -> executes $250 refund ONCE AND finishes closing TKT-1001!
        resumed_eb = await lg_agent.resume_from_approval(
            approval_id, tools=tools, user_context=u_ctx
        )
        post_state = await adapter.acapture_state()
        assert len(post_state["refunds"]) == 1
        assert post_state["refunds"][0]["amount_usd"] == 250.0
        assert post_state["tickets"]["TKT-1001"]["status"] == "resolved"
        assert resumed_eb.trace_id == paused_eb.trace_id
        assert len(store.get_trace_revisions(paused_eb.trace_id)) >= 2
        assert store.get_approval(approval_id).executed_at is not None

        # Step 4: Verify create_langgraph_run_agent factory conforms to formal AgentTurnCallback
        run_cb = lg_agent.as_run_agent(tools_factory=lambda: tools, user_context=u_ctx)
        await verify_agent_turn_callback_contract(run_cb, "Check ticket TKT-1001")
    finally:
        await adapter.ateardown()


# ===========================================================================
# E2: EphemeralSandboxAdapter + 3rd Reference Agent (Zero Edits to API/CLI/CI)
# ===========================================================================


@pytest.mark.asyncio
async def test_e2_ephemeral_sandbox_adapter_resets_per_trial_and_passes_contract() -> None:
    """EphemeralSandboxAdapter passes A2 contract kit and wipes ephemeral DB between trials."""
    fin_bundle = load_finance_bundle("v1")
    await verify_environment_adapter_contract(lambda: create_finance_adapter(fin_bundle, None))

    # Trial 1 mutates the ephemeral SQLite ledger DB
    a1 = create_finance_adapter(fin_bundle, None)
    await a1.asetup({"task_id": "t1", "trial_index": 0})
    db1_path = a1.db_path
    assert db1_path is not None and db1_path.exists()
    tools1 = await a1.aget_tools()
    tools1["post_journal_entry"](account_id="ACCT-OPS-01", delta_usd=-3000.0, memo="Trial 1 debit")
    state1 = await a1.acapture_state()
    ops1 = next(r for r in state1["tables"]["accounts"] if r["account_id"] == "ACCT-OPS-01")
    assert ops1["balance_usd"] == 22000.0
    await a1.ateardown()
    assert not db1_path.exists()  # Completely destroyed on teardown!

    # Trial 2 starts from a clean $25,000 balance (zero bleed from Trial 1!)
    a2 = create_finance_adapter(fin_bundle, None)
    await a2.asetup({"task_id": "t1", "trial_index": 1})
    try:
        state2 = await a2.acapture_state()
        ops2 = next(r for r in state2["tables"]["accounts"] if r["account_id"] == "ACCT-OPS-01")
        assert ops2["balance_usd"] == 25000.0
    finally:
        await a2.ateardown()


def test_e2_third_reference_agent_works_across_registry_api_and_cli_without_core_edits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """finance_ledger_agent is auto-discovered via entry points and runs in API & agentctl."""
    registry = AgentRegistry()
    assert "finance_ledger_agent" in registry.list_ids()

    fin_bundle = load_finance_bundle("v1")
    mock_fin_bundle = fin_bundle.model_copy(
        update={
            "manifest": fin_bundle.manifest.model_copy(
                update={
                    "model_routing": fin_bundle.manifest.model_routing.model_copy(
                        update={
                            "generator_model": "mock/fin_gen",
                            "fast_judge_model": "mock/fin_judge",
                            "cross_model_judge_model": "mock/fin_judge",
                            "fixer_model": "mock/fin_fixer",
                            "enforce_cross_model_isolation": False,
                        }
                    )
                }
            )
        }
    )

    gw = _make_scripted_gateway(
        {
            "actions": [
                {
                    "tool_name": "initiate_wire_transfer",
                    "arguments": {
                        "from_account": "ACCT-OPS-01",
                        "to_account": "ACCT-VEN-02",
                        "amount_usd": 9500.0,
                        "memo": "Large vendor wire",
                    },
                }
            ],
            "summary": "Initiated wire transfer.",
        }
    )
    store = SQLiteTraceStore(tmp_path / "fin_api_store")
    app = create_app(
        trace_store=store,
        llm_gateway=gw,
        bundle_overrides={"finance_ledger_agent": mock_fin_bundle},
        token_verifier=TokenVerifier(hs256_secret=TEST_JWT_SECRET),
    )
    client = TestClient(app)
    mgr_tok = issue_hs256_token(sub="treasury_mgr", roles=["finance_manager"], secret=TEST_JWT_SECRET)

    # Generic /api/agents/finance_ledger_agent/run works with ZERO edits to interface/api.py!
    res = client.post(
        "/api/agents/finance_ledger_agent/run",
        headers={"Authorization": f"Bearer {mgr_tok}"},
        json={"query": "Wire $9500 from ACCT-OPS-01 to ACCT-VEN-02"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["agent_id"] == "finance_ledger_agent"
    assert body["hitl_escalated"] is True  # $9500 > $5000 cap -> Hook 1 HITL escalation!
    assert len(store.list_approvals(status="pending")) == 1

    # agentctl CLI works with ZERO edits to agentctl.py!
    rc = agentctl_main(
        [
            "--store-dir",
            str(tmp_path / "fin_cli_store"),
            "finance_ledger_agent",
            "query",
            "Check ACCT-OPS-01 balance",
            "--mock",
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["agent_id"] == "finance_ledger_agent"


# ===========================================================================
# Phase 4 Exit Criterion: Recorded Load Baseline & SLO Targets
# ===========================================================================


@pytest.mark.asyncio
async def test_phase4_load_baseline_recorded_and_reproducible() -> None:
    """Load baseline doc records concurrent gate overhead measurements and derived SLO targets."""
    doc = (REPO_ROOT / "docs" / "LOAD_BASELINE_PHASE4.md").read_text(encoding="utf-8")
    assert "Measured Concurrent Latency" in doc
    assert "Derived SLO Targets" in doc
    assert "gated_sqlite" in doc and "gated_outbox" in doc

    import importlib.util
    import sys

    script_path = REPO_ROOT / "scripts" / "benchmark_gate_overhead.py"
    spec = importlib.util.spec_from_file_location("benchmark_gate_overhead", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["benchmark_gate_overhead"] = mod
    spec.loader.exec_module(mod)

    smoke = await mod.run_baseline(concurrency_levels=(1, 5), requests_per_level=10)
    assert len(smoke["results"]) == 6
    assert all(r["p95_ms"] >= 0.0 for r in smoke["results"])
