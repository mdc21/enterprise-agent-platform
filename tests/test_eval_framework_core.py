"""Core unit tests for domain-agnostic packages/eval_framework."""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path

import pytest

from agents.rag_km_agent.config import load_agent_bundle
from eval_framework.llm_gateway import (
    CrossModelIsolationError,
    assert_cross_model_isolation,
)
from eval_framework.pii_redactor import PIIRedactor
from eval_framework.schemas import (
    AgentBundle,
    ExecutionBundle,
    RegressionCandidate,
    VerifierResult,
    VerifierSpec,
)
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import (
    Verifier,
    VerifierEngine,
    VerifierRegistry,
    compute_cumulative_reward,
)


def test_cross_model_isolation_enforced():
    gen_fam, judge_fam = assert_cross_model_isolation(
        "gemini/gemini-3.5-flash-lite", "ollama/qwen2.5-coder:7b"
    )
    assert gen_fam == "google_gemini"
    assert judge_fam == "alibaba_qwen"

    with pytest.raises(CrossModelIsolationError):
        assert_cross_model_isolation(
            "gemini/gemini-3.5-flash-lite",
            "gemini/gemini-2.5-pro",
            enforce=True,
        )


def test_pii_redactor_scrubs_sensitive_data_preserves_policy_numbers():
    redactor = PIIRedactor()
    bundle = ExecutionBundle(
        agent_id="rag_km_agent",
        agent_version="v1",
        environment="production",
        task_input=(
            "Contact jane.doe@apexcloud.io (SSN 123-45-6789, phone 415-555-0199) "
            "whose salary is $185,000 about the $750 ergonomic stipend."
        ),
        output="The annual ergonomic stipend is $750 and hotel cap is $400/night.",
    )
    redacted, counts = redactor.redact_bundle(bundle)

    assert "jane.doe@apexcloud.io" not in redacted.task_input
    assert "123-45-6789" not in redacted.task_input
    assert "415-555-0199" not in redacted.task_input
    assert "$185,000" not in redacted.task_input
    assert "[REDACTED_EMAIL]" in redacted.task_input
    assert "[REDACTED_SSN]" in redacted.task_input
    assert "[REDACTED_SALARY]" in redacted.task_input
    # Legitimate policy figures preserved
    assert "$750" in redacted.task_input
    assert "$750" in redacted.output
    assert "$400/night" in redacted.output
    assert counts["email"] == 1 and counts["ssn"] == 1 and counts["salary"] == 1


def test_weighted_cumulative_reward_excludes_inactive_verifiers():
    results = [
        VerifierResult(verifier_id="a", score=1.0, passed=True, explanation="ok", weight=0.25),
        VerifierResult(verifier_id="b", score=0.5, passed=False, explanation="half", weight=0.50),
        VerifierResult(
            verifier_id="c",
            score=0.0,
            passed=True,
            explanation="skipped",
            skipped=True,
            weight=0.25,
        ),
    ]
    reward, weight_sum = compute_cumulative_reward(results)
    # Active weights: 0.25 + 0.50 = 0.75; weighted sum = 0.25*1.0 + 0.50*0.5 = 0.50 => 0.666667
    assert weight_sum == 0.75
    assert reward == pytest.approx(0.50 / 0.75, abs=1e-5)


class SlowLLMVerifier(Verifier):
    verifier_id = "source_grounding"
    kind = "fast_llm"

    async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
        await asyncio.sleep(0.3)
        return VerifierResult(verifier_id=self.verifier_id, score=0.9, passed=True, explanation="ok")


class FastDeterministicVerifier(Verifier):
    verifier_id = "citation_validity"
    kind = "deterministic"

    async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
        return VerifierResult(
            verifier_id=self.verifier_id,
            score=1.0,
            passed=True,
            explanation="citations verified",
        )


@pytest.mark.asyncio
async def test_blocking_verifier_timeout_fails_safe_and_logs_alert(tmp_path: Path):
    store = SQLiteTraceStore(tmp_path / "store")
    bundle = load_agent_bundle("v1")
    # Set tight 60ms blocking budget to trigger timeout on SlowLLMVerifier (300ms)
    tight_bundle = bundle.model_copy(
        update={
            "manifest": bundle.manifest.model_copy(
                update={
                    "execution_profile": bundle.manifest.execution_profile.model_copy(
                        update={"blocking_timeout_ms": 60}
                    )
                }
            )
        }
    )

    registry = VerifierRegistry()
    registry.register(FastDeterministicVerifier())
    registry.register(SlowLLMVerifier())
    engine = VerifierEngine(registry, trace_store=store)

    exec_bundle = ExecutionBundle(
        agent_id="rag_km_agent",
        agent_version="v1",
        task_input="What is the home office stipend?",
        output="It is $750 [HR-REMOTE-2026-v3].",
    )
    record = await engine.evaluate_stage(
        exec_bundle,
        tight_bundle,
        modes=("pre_delivery",),
        stage="pre_delivery",
        enforce_blocking_timeout=True,
    )

    # Degrade path visibly records assurance_level="degraded" without crashing chat
    assert record.passed_all_blocking is True
    assert record.assurance_level == "degraded"
    assert exec_bundle.assurance_level == "degraded"
    assert "verifier_timeout:source_grounding" in record.alerts
    timed_out = next(r for r in record.results if r.verifier_id == "source_grounding")
    assert timed_out.timed_out is True and timed_out.skipped is True
    assert record.cumulative_reward == 1.0  # Only active citation_validity counted

    audit_lines = store.audit_log_path.read_text(encoding="utf-8").splitlines()
    assert any("verifier_timeout" in line for line in audit_lines)


def test_trace_store_calibration_sampling_and_regression_promotion(tmp_path: Path):
    store = SQLiteTraceStore(tmp_path / "store", rng=random.Random(42))
    exec_bundle = ExecutionBundle(
        agent_id="rag_km_agent",
        agent_version="v1",
        environment="production",
        task_input="My email is bob@apexcloud.io; what is PTO?",
        output="Flexible PTO [HR-LEAVE-2026-v2].",
    )
    store.save_trace(exec_bundle)
    loaded = store.get_trace(exec_bundle.trace_id)
    assert loaded is not None
    assert "[REDACTED_EMAIL]" in loaded.task_input

    # Force 100% calibration sampling to test human calibration queue + agreement stats
    from eval_framework.schemas import EvaluationRecord

    eval_rec = EvaluationRecord(
        trace_id=exec_bundle.trace_id,
        agent_id="rag_km_agent",
        agent_version="v1",
        stage="async_post",
        cumulative_reward=0.9,
        results=[
            VerifierResult(
                verifier_id="source_grounding",
                score=0.9,
                passed=True,
                explanation="grounded",
                weight=0.3,
            )
        ],
    )
    store.save_evaluation(eval_rec, bundle=exec_bundle, calibration_sample_rate=1.0)
    cal_items = store.list_calibration_items(status="pending")
    assert len(cal_items) == 1
    assert "[REDACTED_EMAIL]" in cal_items[0].task_input

    store.record_human_calibration(
        cal_items[0].audit_id,
        human_scores={"source_grounding": 1.0},
        reviewer_notes="Fully accurate.",
    )
    agreement = store.compute_judge_human_agreement()
    assert agreement["source_grounding"]["mae"] == 0.1
    assert agreement["source_grounding"]["within_0_25_rate"] == 1.0

    # Regression candidate promotion to JSONL
    cand = RegressionCandidate(
        trace_id=exec_bundle.trace_id,
        agent_id="rag_km_agent",
        agent_version="v1",
        task_input="Email bob@apexcloud.io failed grounding",
        cumulative_reward=0.45,
        failure_tags=["failed:source_grounding"],
        trigger_reason="cumulative_reward<0.70",
    )
    cid = store.enqueue_regression_candidate(cand)
    store.review_regression_candidate(cid, reviewer_id="rev_core", decision="approved", notes="Valid failure.")
    out_jsonl = tmp_path / "failures.jsonl"
    store.promote_regression_candidate_to_jsonl(cid, out_jsonl, actor_id="rev_core")
    row = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
    assert "[REDACTED_EMAIL]" in row["query"]
    assert row["trace_id"] == exec_bundle.trace_id


def test_agent_bundle_save_and_reload_roundtrip(tmp_path: Path):
    v1 = load_agent_bundle("v1")
    out_dir = tmp_path / "v1_copy"
    v1.save_to_dir(out_dir)
    reloaded = AgentBundle.from_dir(out_dir)
    assert reloaded.manifest == v1.manifest
    assert reloaded.domain_config == v1.domain_config
    assert len(reloaded.verifiers) == len(v1.verifiers)
    assert reloaded.prompts.keys() == v1.prompts.keys()
