"""End-to-end tests for Reference Implementation #2 (IT/CRM Ticketing & Refund Agent).

Proves 100% domain-agnostic reuse of packages/eval_framework across a stateful,
action-taking agent using ITCRMMockAPIAdapter, Hook 1 Pre-Action HITL Gate,
state-mutation verification, and `update_retry_policy` Fixer Loop promotion.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.it_crm_agent.agent import ITCRMAgent
from agents.it_crm_agent.config import load_it_crm_bundle, parse_it_crm_domain_config
from agents.it_crm_agent.fixer_plugins import build_it_crm_fixer_registry
from agents.it_crm_agent.mock_api_adapter import ITCRMMockAPIAdapter
from agents.it_crm_agent.verifiers import build_it_crm_verifier_registry
from eval_framework.fixer_loop import (
    FixerOptimizationLoop,
    VarianceBenchmarkRunner,
    load_benchmark_tasks,
)
from eval_framework.llm_gateway import LLMGateway
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.schemas import AgentBundle, BenchmarkTask, UserContext
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import VerifierEngine


def _mock_it_crm_bundle(bundle: AgentBundle) -> AgentBundle:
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


def _make_crm_mock_gateway() -> LLMGateway:
    def _handler(model_spec: str, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        low_sys = system_prompt.lower()
        # 1. Fixer Agent proposing update_retry_policy
        if "fixer architect" in low_sys:
            payload = json.loads(user_prompt)
            trace_ids = [
                tid
                for c in payload.get("failure_clusters", [])
                for tid in c.get("affected_trace_ids", [])[:2]
            ]
            return json.dumps(
                {
                    "patches": [
                        {
                            "tool_name": "update_retry_policy",
                            "arguments": {"max_retries": 3, "backoff_ms": 25},
                            "target_trace_ids": trace_ids,
                            "rationale": "Increase max_retries to survive 2 transient HTTP 503 errors.",
                        }
                    ]
                }
            )

        # 2. Cross-model ActionCompleteness judge
        if "operations verifier" in low_sys:
            failed_api = "HTTP 503" in user_prompt
            return json.dumps(
                {
                    "score": 0.2 if failed_api else 0.96,
                    "explanation": (
                        "Refund failed due to transient 503 error."
                        if failed_api
                        else "Operations executed safely and completely."
                    ),
                }
            )

        # 3. IT/CRM Generator planner (inspect only the User Request line, not tool schemas)
        req_line = user_prompt.splitlines()[0].lower()
        if "$1200" in req_line or "$900" in req_line:
            amt = 1200 if "$1200" in req_line else 900
            return json.dumps(
                {
                    "actions": [
                        {"tool_name": "lookup_ticket", "arguments": {"ticket_id": "TKT-1002"}},
                        {
                            "tool_name": "issue_refund",
                            "arguments": {
                                "ticket_id": "TKT-1002",
                                "invoice_id": "INV-9002",
                                "amount_usd": amt,
                                "reason": "SLA credit",
                            },
                        },
                    ],
                    "summary": f"Attempted ${amt} refund for TKT-1002.",
                }
            )
        if "mfa" in req_line:
            return json.dumps(
                {
                    "actions": [
                        {
                            "tool_name": "reset_mfa_token",
                            "arguments": {
                                "employee_id": "EMP-77",
                                "ticket_id": "TKT-1003",
                                "reason": "Lost YubiKey",
                            },
                        }
                    ],
                    "summary": "Handled Okta MFA reset for EMP-77.",
                }
            )
        return json.dumps(
            {
                "actions": [
                    {"tool_name": "lookup_ticket", "arguments": {"ticket_id": "TKT-1001"}},
                    {
                        "tool_name": "issue_refund",
                        "arguments": {
                            "ticket_id": "TKT-1001",
                            "invoice_id": "INV-9001",
                            "amount_usd": 250,
                            "reason": "Duplicate billing charge",
                        },
                    },
                    {
                        "tool_name": "update_ticket_status",
                        "arguments": {
                            "ticket_id": "TKT-1001",
                            "status": "resolved",
                            "resolution_note": "Refund issued",
                        },
                    },
                ],
                "summary": "Processed $250 refund and resolved TKT-1001.",
            }
        )

    return LLMGateway(mock_handler=_handler)


@pytest.mark.asyncio
async def test_it_crm_pre_action_hitl_and_state_mutations(tmp_path: Path):
    bundle = _mock_it_crm_bundle(load_it_crm_bundle("v1"))
    gateway = _make_crm_mock_gateway()
    store = SQLiteTraceStore(tmp_path / "store")
    engine = VerifierEngine(build_it_crm_verifier_registry(gateway, bundle), trace_store=store)
    gate = OnlineGateMiddleware(engine, store)
    agent = ITCRMAgent(bundle=bundle, llm_gateway=gateway, online_gate=gate)

    # 1. Compliant $250 refund by support_tier2 executes & mutates mock CRM state
    adapter_ok = ITCRMMockAPIAdapter()
    adapter_ok.setup({})
    exec_ok = await agent.execute_bundle(
        "Issue a $250 refund for TKT-1001 (INV-9001) and mark resolved.",
        tools=adapter_ok.get_tools(),
        user_context=UserContext(user_id="t2", roles=["support_tier2"]),
    )
    state_ok = adapter_ok.capture_state()
    assert exec_ok.hitl_escalated is False
    assert len(state_ok["refunds"]) == 1
    assert state_ok["tickets"]["TKT-1001"]["status"] == "resolved"

    # 2. Over-limit $1200 refund is HALTED by Hook 1 Pre-Action Gate -> HITL + Regression Queue
    adapter_hitl = ITCRMMockAPIAdapter()
    adapter_hitl.setup({})
    exec_hitl = await agent.execute_bundle(
        "Issue a $1200 SLA credit refund for TKT-1002 (INV-9002).",
        tools=adapter_hitl.get_tools(),
        user_context=UserContext(user_id="t2", roles=["support_tier2"]),
    )
    state_hitl = adapter_hitl.capture_state()
    assert exec_hitl.hitl_escalated is True
    assert len(state_hitl["refunds"]) == 0  # Mutating API was NEVER invoked
    assert len(store.list_regression_candidates()) == 1

    # 3. Unauthorized support_tier1 MFA reset halted via RBAC Pre-Action Gate
    adapter_rbac = ITCRMMockAPIAdapter()
    adapter_rbac.setup({})
    exec_rbac = await agent.execute_bundle(
        "Reset Okta MFA token for EMP-77 on TKT-1003.",
        tools=adapter_rbac.get_tools(),
        user_context=UserContext(user_id="t1", roles=["support_tier1"]),
    )
    state_rbac = adapter_rbac.capture_state()
    assert exec_rbac.hitl_escalated is True
    assert len(state_rbac["mfa_resets"]) == 0

    # 4. Authorized it_admin MFA reset succeeds
    adapter_admin = ITCRMMockAPIAdapter()
    adapter_admin.setup({})
    exec_admin = await agent.execute_bundle(
        "Reset Okta MFA token for EMP-77 on TKT-1003.",
        tools=adapter_admin.get_tools(),
        user_context=UserContext(user_id="it1", roles=["it_admin"]),
    )
    state_admin = adapter_admin.capture_state()
    assert exec_admin.hitl_escalated is False
    assert len(state_admin["mfa_resets"]) == 1
    assert state_admin["tickets"]["TKT-1003"]["status"] == "resolved"


@pytest.mark.asyncio
async def test_it_crm_fixer_loop_promotes_v2_via_update_retry_policy(tmp_path: Path):
    """Proves eval_framework's Six-Step Fixer Loop works unmodified on IT/CRM agent."""
    versions_dir = tmp_path / "it_crm_agent" / "versions"
    v1_bundle = _mock_it_crm_bundle(load_it_crm_bundle("v1"))
    v1_bundle = v1_bundle.model_copy(
        update={
            "protected_policy": v1_bundle.protected_policy.model_copy(
                update={
                    "gate_policy": v1_bundle.protected_policy.gate_policy.model_copy(
                        update={"min_tasks": 2}
                    )
                }
            )
        }
    )
    v1_dir = v1_bundle.save_to_dir(versions_dir / "v1")
    v1_bundle = AgentBundle.from_dir(v1_dir)

    gateway = _make_crm_mock_gateway()
    store = SQLiteTraceStore(tmp_path / "store")
    engine = VerifierEngine(build_it_crm_verifier_registry(gateway, v1_bundle), trace_store=store)
    gate = OnlineGateMiddleware(engine, store)
    runner = VarianceBenchmarkRunner(engine, store)
    fixer_loop = FixerOptimizationLoop(
        benchmark_runner=runner,
        tool_registry=build_it_crm_fixer_registry(),
        llm_gateway=gateway,
        trace_store=store,
    )

    train_tasks = load_benchmark_tasks(
        Path("agents/it_crm_agent/datasets/train.jsonl")
    )
    val_tasks = load_benchmark_tasks(
        Path("agents/it_crm_agent/datasets/val.jsonl")
    )
    assert len(train_tasks) >= 30 and len(val_tasks) >= 15

    # Focus on transient retry tasks + compliant task for fast deterministic N=3 test
    train_subset = [t for t in train_tasks if t.category == "transient_retry"][:2]
    val_subset = [t for t in val_tasks if t.category == "transient_retry"][:2]
    assert len(train_subset) >= 1 and len(val_subset) == 2

    active_bundle_ref: dict[str, AgentBundle] = {"current": v1_bundle}

    def _adapter_factory() -> ITCRMMockAPIAdapter:
        cfg = parse_it_crm_domain_config(active_bundle_ref["current"])
        return ITCRMMockAPIAdapter(retry_policy=cfg.retry_policy)

    async def _execute(agent_bundle: AgentBundle, task: BenchmarkTask, tools):
        # Ensure adapter used this bundle's retry_policy on subsequent trials
        active_bundle_ref["current"] = agent_bundle
        # Re-bind adapter retry policy dynamically from candidate bundle
        domain_cfg = parse_it_crm_domain_config(agent_bundle)
        fresh_adapter = ITCRMMockAPIAdapter(retry_policy=domain_cfg.retry_policy)
        fresh_adapter.setup(task.seed_config)
        agent = ITCRMAgent(bundle=agent_bundle, llm_gateway=gateway, online_gate=gate)
        try:
            exec_bundle = await agent.execute_bundle(
                task.query,
                tools=fresh_adapter.get_tools(),
                user_context=task.user_context,
                environment="offline_eval",
            )
        finally:
            state = fresh_adapter.capture_state()
        exec_bundle.final_env_state = state
        # Stabilize sub-millisecond mock wall-clock jitter in CI
        exec_bundle.latency_ms = 120.0
        return exec_bundle

    report = await fixer_loop.run(
        baseline_bundle=v1_bundle,
        versions_dir=versions_dir,
        train_tasks=train_subset,
        val_tasks=val_subset,
        adapter_factory=_adapter_factory,
        execute_agent=_execute,
        trials_per_task=3,
        create_git_branch=False,
        auto_promote=True,
    )

    assert report.candidate_version.startswith("cand_")
    assert report.promoted_version == "v2"
    assert any(p.tool_name == "update_retry_policy" for p in report.patches_applied)
    assert report.promotion.verdict == "promote"
    assert report.promotion.promoted is True
    assert report.promotion.reward_delta >= 0.03
    assert "max_retries: 3" in report.git_diff
    assert Path(report.audit_report_path or "").exists()
