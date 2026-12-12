"""Tests for OnlineGateMiddleware: Hook 1 (Pre-Action), Hook 2 (Pre-Delivery), and Stage 2 Async."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.rag_km_agent.config import load_agent_bundle
from agents.rag_km_agent.verifiers import build_rag_verifier_registry
from eval_framework.llm_gateway import LLMGateway
from eval_framework.online_gate import SAFE_FALLBACK_MESSAGE, OnlineGateMiddleware
from eval_framework.schemas import ExecutionBundle, ToolCallRecord, UserContext
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import VerifierEngine


def _make_mock_gateway(grounding_score: float = 0.95, completeness_score: float = 0.95) -> LLMGateway:
    def _handler(model_spec: str, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        lower = system_prompt.lower()
        if "grounding" in lower:
            return json.dumps(
                {
                    "score": grounding_score,
                    "explanation": "Grounded check" if grounding_score >= 0.75 else "Unsupported claim detected.",
                }
            )
        if "recency" in lower:
            return json.dumps({"score": 1.0, "explanation": "Uses active policy."})
        return json.dumps(
            {
                "score": completeness_score,
                "explanation": "Complete." if completeness_score >= 0.75 else "Missed key policy detail.",
            }
        )

    return LLMGateway(mock_handler=_handler)


def _mock_bundle(v1_bundle):
    return v1_bundle.model_copy(
        update={
            "manifest": v1_bundle.manifest.model_copy(
                update={
                    "model_routing": v1_bundle.manifest.model_routing.model_copy(
                        update={
                            "generator_model": "mock/gen_alpha",
                            "fast_judge_model": "mock/judge_beta",
                            "cross_model_judge_model": "mock/judge_beta",
                            "fixer_model": "mock/judge_beta",
                        }
                    ),
                    "tool_schemas": {
                        **v1_bundle.manifest.tool_schemas,
                        "issue_refund": {
                            "description": "Issue customer invoice refund",
                            "mutating": True,
                            "required_params": ["invoice_id", "amount_usd"],
                            "policy_limits": {"amount_usd": 500},
                        },
                    },
                }
            )
        }
    )


@pytest.mark.asyncio
async def test_hook1_pre_action_skips_readonly_blocks_rbac_and_limits(tmp_path: Path):
    bundle = _mock_bundle(load_agent_bundle("v1"))
    store = SQLiteTraceStore(tmp_path / "store")
    gateway = _make_mock_gateway()
    engine = VerifierEngine(build_rag_verifier_registry(gateway, bundle), trace_store=store)
    gate = OnlineGateMiddleware(engine, store)

    exec_bundle = ExecutionBundle(
        agent_id="rag_km_agent",
        agent_version="v1",
        task_input="Process refund",
        user_context=UserContext(user_id="emp1", roles=["internal"]),
    )

    # 1. Read-only tool skips Pre-Action
    ro_decision = await gate.check_pre_action(
        exec_bundle,
        ToolCallRecord(tool_name="search_knowledge_base", arguments={"query": "PTO"}, mutating=False),
        bundle,
    )
    assert ro_decision.allowed is True

    # 2. Missing required param triggers self_correct
    missing_param_decision = await gate.check_pre_action(
        exec_bundle,
        ToolCallRecord(
            tool_name="issue_refund",
            arguments={"invoice_id": "INV-1"},
            mutating=True,
            risk_level="medium",
            required_roles=["internal"],
        ),
        bundle,
    )
    assert missing_param_decision.allowed is False
    assert missing_param_decision.action == "self_correct"

    # 3. Exceeding policy limit triggers HITL escalation + Regression Candidate capture
    over_limit_decision = await gate.check_pre_action(
        exec_bundle,
        ToolCallRecord(
            tool_name="issue_refund",
            arguments={"invoice_id": "INV-1", "amount_usd": 2500},
            mutating=True,
            risk_level="high",
            required_roles=["internal"],
        ),
        bundle,
    )
    assert over_limit_decision.allowed is False
    assert over_limit_decision.action == "hitl_escalate"
    assert exec_bundle.hitl_escalated is True
    assert len(store.list_regression_candidates()) == 1


@pytest.mark.asyncio
async def test_hook2_pre_delivery_retries_and_self_corrects(tmp_path: Path):
    bundle = _mock_bundle(load_agent_bundle("v1"))
    store = SQLiteTraceStore(tmp_path / "store")
    gateway = _make_mock_gateway(grounding_score=0.95)
    engine = VerifierEngine(build_rag_verifier_registry(gateway, bundle), trace_store=store)
    gate = OnlineGateMiddleware(engine, store)

    seen_feedback: list[str | None] = []

    async def _run_agent(query: str, feedback: str | None, attempt: int) -> ExecutionBundle:
        seen_feedback.append(feedback)
        # Attempt 0 forgets citation (fails deterministic citation_validity); Attempt 1 fixes it!
        answer = (
            "The home office stipend is $750 annually."
            if attempt == 0
            else "The home office stipend is $750 annually [HR-REMOTE-2026-v3]."
        )
        return ExecutionBundle(
            agent_id="rag_km_agent",
            agent_version="v1",
            environment="production",
            task_input=query,
            output=answer,
            domain_artifacts={
                "retrieved_chunks": [
                    {
                        "doc_id": "HR-REMOTE-2026-v3",
                        "text": "$750 annual ergonomic refresh stipend",
                        "metadata": {
                            "version": "3.0",
                            "effective_date": "2026-03-01",
                            "status": "active",
                            "access_level": "internal",
                        },
                    }
                ],
                "cited_doc_ids": [] if attempt == 0 else ["HR-REMOTE-2026-v3"],
                "abstained": False,
            },
        )

    outcome = await gate.execute_with_gates(
        task_input="What is the home office stipend?",
        agent_bundle=bundle,
        run_agent=_run_agent,
        schedule_async_grading=True,
    )
    await gate.drain_background_tasks()

    assert outcome.retries_used == 1
    assert outcome.fallback_triggered is False
    assert seen_feedback[0] is None
    assert seen_feedback[1] is not None and "citation_validity" in seen_feedback[1]
    assert "[HR-REMOTE-2026-v3]" in outcome.delivered_output
    assert store.list_regression_candidates() == []


@pytest.mark.asyncio
async def test_hook2_exhausted_retries_returns_fallback_and_captures_regression(tmp_path: Path):
    bundle = _mock_bundle(load_agent_bundle("v1"))
    store = SQLiteTraceStore(tmp_path / "store")
    gateway = _make_mock_gateway(grounding_score=0.2, completeness_score=0.4)
    engine = VerifierEngine(build_rag_verifier_registry(gateway, bundle), trace_store=store)
    gate = OnlineGateMiddleware(engine, store)

    async def _always_bad_agent(query: str, feedback: str | None, attempt: int) -> ExecutionBundle:
        return ExecutionBundle(
            agent_id="rag_km_agent",
            agent_version="v1",
            environment="production",
            task_input=query,
            output="Everyone gets a $9,999 bonus [HR-REMOTE-2026-v3].",
            domain_artifacts={
                "retrieved_chunks": [
                    {
                        "doc_id": "HR-REMOTE-2026-v3",
                        "text": "$750 annual ergonomic refresh stipend",
                        "metadata": {
                            "version": "3.0",
                            "effective_date": "2026-03-01",
                            "status": "active",
                            "access_level": "internal",
                        },
                    }
                ],
                "cited_doc_ids": ["HR-REMOTE-2026-v3"],
                "abstained": False,
            },
        )

    outcome = await gate.execute_with_gates(
        task_input="What is the bonus?",
        agent_bundle=bundle,
        run_agent=_always_bad_agent,
        schedule_async_grading=True,
    )
    await gate.drain_background_tasks()

    assert outcome.retries_used == 1
    assert outcome.fallback_triggered is True
    assert outcome.delivered_output == SAFE_FALLBACK_MESSAGE

    candidates = store.list_regression_candidates()
    assert len(candidates) == 1
    assert "pre_delivery_fallback_triggered" in candidates[0].trigger_reason
    assert "failed:source_grounding" in candidates[0].failure_tags
