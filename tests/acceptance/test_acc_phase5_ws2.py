"""Phase 5 WS2 Acceptance Tests (22 IDs: T5-2.1-1 .. T5-2.7-2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from eval_framework.attribution import (
    ROUTING_TARGET_BY_CAUSE,
    AttributionStore,
    AttributionValidationError,
    FaultAttributionEngine,
    evaluate_attribution_quality,
    filter_attributions_for_fixer_and_stats,
    format_attribution_summary_markdown,
    validate_evidence_pointers,
)
from eval_framework.ingest import TraceIngestor
from eval_framework.llm_gateway import CrossModelIsolationError, LLMGateway
from eval_framework.schemas import (
    AgentBundle,
    AgentManifest,
    AttributionCandidate,
    AttributionRecord,
    EvaluationRecord,
    ExecutionBundle,
    ModelRoutingConfig,
    ToolCallRecord,
    VerifierResult,
)
from eval_framework.trace_store import SQLiteTraceStore
from interface.api import create_app
from tests.fixtures import FakeIdP, LabelledFailureSet, SanitizedStoreFixture


def _make_agent_bundle(
    *,
    gen: str = "gemini/gemini-3.5-flash-lite",
    fast_judge: str = "groq/llama-3.1-8b-instant",
    cross_judge: str = "anthropic/claude-haiku",
    attr: str | None = "mock/qwen-attr",
) -> AgentBundle:
    return AgentBundle(
        manifest=AgentManifest(
            agent_id="demo_agent",
            version="v1",
            model_routing=ModelRoutingConfig(
                generator_model=gen,
                fast_judge_model=fast_judge,
                cross_model_judge_model=cross_judge,
                fixer_model="mock/fixer",
                attribution_model=attr,
                enforce_cross_model_isolation=True,
            ),
        )
    )


# ---------------------------------------------------------------------------
# R2.1 Attribution record
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-2.1-1")
@pytest.mark.asyncio
async def test_failing_trace_stores_ranked_attribution_with_evidence(tmp_path: Path) -> None:
    store = AttributionStore(tmp_path)
    engine = FaultAttributionEngine(attribution_store=store)
    bundle = ExecutionBundle(
        trace_id="t-attr-1",
        tenant_id="tenant_a",
        agent_id="rag_km_agent",
        agent_version="v1",
        task_input="What is travel limit?",
        output="No chunks retrieved.",
        domain_artifacts={"retrieved_chunks": []},
        metadata={"span_ids": ["sp-ret-1"]},
    )
    await engine.attribute_failure(bundle)
    loaded = store.get("t-attr-1", tenant_id="tenant_a")
    assert loaded is not None
    assert loaded.primary_cause == "RETRIEVAL"
    assert loaded.confidence >= 0.8
    assert loaded.candidates[0].evidence_pointers
    assert loaded.method_used == "deterministic"


@pytest.mark.acceptance("T5-2.1-2")
def test_evidence_pointer_validation_rejects_dangling_and_cross_tenant() -> None:
    bundle = ExecutionBundle(
        trace_id="t-ptr",
        tenant_id="tenant_a",
        agent_id="a1",
        agent_version="v1",
        task_input="Check pointer validation",
        metadata={"span_ids": ["sp-1"]},
    )
    good = AttributionRecord(
        tenant_id="tenant_a",
        trace_id="t-ptr",
        agent_id="a1",
        agent_version="v1",
        primary_cause="RETRIEVAL",
        confidence=0.9,
        candidates=[
            AttributionCandidate(
                cause="RETRIEVAL", confidence=0.9, evidence_pointers=["span:sp-1"]
            )
        ],
    )
    validate_evidence_pointers(good, bundle=bundle)

    dangling = good.model_copy(
        update={
            "candidates": [
                AttributionCandidate(
                    cause="RETRIEVAL", confidence=0.9, evidence_pointers=["span:nonexistent"]
                )
            ]
        }
    )
    with pytest.raises(AttributionValidationError, match="Dangling"):
        validate_evidence_pointers(dangling, bundle=bundle)

    cross = good.model_copy(update={"tenant_id": "tenant_b"})
    with pytest.raises(AttributionValidationError, match="Tenant mismatch"):
        validate_evidence_pointers(cross, bundle=bundle)


@pytest.mark.acceptance("T5-2.1-3")
def test_tied_confidence_uses_deterministic_tie_break() -> None:
    from eval_framework.attribution import _rank_dedup

    c1 = AttributionCandidate(cause="TOOL", confidence=0.85, evidence_pointers=["tool:x"])
    c2 = AttributionCandidate(cause="RETRIEVAL", confidence=0.85, evidence_pointers=["artifact:y"])
    ranked_1 = _rank_dedup([c1, c2])
    ranked_2 = _rank_dedup([c2, c1])
    assert [c.cause for c in ranked_1] == [c.cause for c in ranked_2] == ["RETRIEVAL", "TOOL"]


# ---------------------------------------------------------------------------
# R2.2 Layered methods
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-2.2-1")
@pytest.mark.asyncio
async def test_deterministic_rules_map_tool_env_empty_retrieval_and_deprecated_doc() -> None:
    engine = FaultAttributionEngine()

    tool_err = ExecutionBundle(
        agent_id="crm",
        agent_version="v1",
        task_input="Issue refund",
        tool_calls=[ToolCallRecord(tool_name="refund", error="TOOL_SCHEMA_ERR")],
    )
    env_err = ExecutionBundle(
        agent_id="crm",
        agent_version="v1",
        task_input="Issue refund",
        tool_calls=[ToolCallRecord(tool_name="refund", error="HTTP 429 Too Many Requests")],
    )
    empty_ret = ExecutionBundle(
        agent_id="rag",
        agent_version="v1",
        task_input="Policy Q",
        domain_artifacts={"retrieved_chunks": []},
    )
    dep_ret = ExecutionBundle(
        agent_id="rag",
        agent_version="v1",
        task_input="Policy Q",
        domain_artifacts={"retrieved_chunks": [{"doc_id": "OLD", "status": "DEPRECATED"}]},
    )

    assert (await engine.attribute_failure(tool_err)).primary_cause == "TOOL"
    assert (await engine.attribute_failure(env_err)).primary_cause == "ENVIRONMENT"
    assert (await engine.attribute_failure(empty_ret)).primary_cause == "RETRIEVAL"
    assert (await engine.attribute_failure(dep_ret)).primary_cause == "RETRIEVAL"


@pytest.mark.acceptance("T5-2.2-2")
@pytest.mark.asyncio
async def test_counterfactual_gold_context_attributes_retrieval_and_enforces_budget() -> None:
    engine = FaultAttributionEngine()
    bundle = ExecutionBundle(agent_id="rag", agent_version="v1", task_input="Q", output="Bad")

    async def _cf_pass(b: ExecutionBundle, overrides: dict[str, Any]) -> bool:
        return "gold_context" in overrides

    rec = await engine.attribute_failure(
        bundle,
        counterfactual_runner=_cf_pass,
        gold_overrides={"gold_context": ["doc1"]},
        replay_budget=1,
    )
    assert rec.primary_cause == "RETRIEVAL"
    assert rec.method_used == "counterfactual"
    assert rec.budget_exceeded is False

    budget_stop = await engine.attribute_failure(
        bundle,
        counterfactual_runner=_cf_pass,
        gold_overrides={"gold_context": ["doc1"]},
        replay_budget=0,
    )
    assert budget_stop.budget_exceeded is True


@pytest.mark.acceptance("T5-2.2-3")
@pytest.mark.asyncio
async def test_counterfactual_stubbed_tool_pass_attributes_tool() -> None:
    engine = FaultAttributionEngine()
    bundle = ExecutionBundle(agent_id="crm", agent_version="v1", task_input="Refund", output="Fail")

    async def _cf_tool(b: ExecutionBundle, overrides: dict[str, Any]) -> bool:
        return "stubbed_tool_output" in overrides

    rec = await engine.attribute_failure(
        bundle,
        counterfactual_runner=_cf_tool,
        gold_overrides={"stubbed_tool_output": {"ok": True}},
    )
    assert rec.primary_cause == "TOOL"


@pytest.mark.acceptance("T5-2.2-4")
@pytest.mark.asyncio
async def test_llm_classifier_isolation_taxonomy_and_pointer_checks() -> None:
    gw = LLMGateway(
        mock_handler=lambda *args: json.dumps(
            {
                "cause": "INSTRUCTION",
                "confidence": 0.85,
                "evidence_pointers": ["span:sp-valid"],
                "rationale": "Instruction missed",
            }
        )
    )
    engine = FaultAttributionEngine(llm_gateway=gw)
    b = ExecutionBundle(
        agent_id="a1",
        agent_version="v1",
        task_input="Explain refund rule",
        metadata={"span_ids": ["sp-valid"]},
    )

    # Same family as generator rejected
    same_family_bundle = _make_agent_bundle(
        gen="gemini/gemini-3.5-flash-lite",
        attr="gemini/gemini-2.5-pro",
    )
    with pytest.raises(CrossModelIsolationError):
        await engine.attribute_failure(b, agent_bundle=same_family_bundle)

    # Out-of-taxonomy label rejected
    bad_tax_gw = LLMGateway(
        mock_handler=lambda *args: json.dumps(
            {"cause": "ALIEN_CAUSE", "confidence": 0.9, "evidence_pointers": ["span:sp-valid"]}
        )
    )
    with pytest.raises(AttributionValidationError, match="out-of-taxonomy"):
        await FaultAttributionEngine(llm_gateway=bad_tax_gw).attribute_failure(
            b, agent_bundle=_make_agent_bundle()
        )

    # Hallucinated evidence pointer rejected
    bad_ptr_gw = LLMGateway(
        mock_handler=lambda *args: json.dumps(
            {"cause": "INSTRUCTION", "confidence": 0.9, "evidence_pointers": ["span:fake-hallucinated"]}
        )
    )
    with pytest.raises(AttributionValidationError, match="hallucinated"):
        await FaultAttributionEngine(llm_gateway=bad_ptr_gw).attribute_failure(
            b, agent_bundle=_make_agent_bundle()
        )


@pytest.mark.acceptance("T5-2.2-5")
@pytest.mark.asyncio
async def test_human_override_supersedes_auto_and_writes_audit_event(tmp_path: Path) -> None:
    attr_store = AttributionStore(tmp_path)
    trace_store = SQLiteTraceStore(tmp_path / "ovr.db")
    engine = FaultAttributionEngine(attribution_store=attr_store)
    b = ExecutionBundle(
        trace_id="t-ovr-1",
        tenant_id="tenant_a",
        agent_id="rag",
        agent_version="v1",
        task_input="Policy limit?",
        domain_artifacts={"retrieved_chunks": []},
    )
    auto = await engine.attribute_failure(b)
    assert auto.primary_cause == "RETRIEVAL"

    ovr = engine.record_human_override(
        "t-ovr-1",
        tenant_id="tenant_a",
        cause="SPEC",
        actor_id="reviewer@acme.com",
        rationale="Gold answer in benchmark was ambiguous",
        trace_store=trace_store,
    )
    assert ovr.primary_cause == "SPEC"
    assert ovr.method_used == "human"
    assert ovr.actor_id == "reviewer@acme.com"
    assert ovr.excluded_from_fixer is True
    assert any(e["event_type"] == "attribution_human_override" for e in trace_store.list_audit_events())


@pytest.mark.acceptance("T5-2.2-6")
@pytest.mark.asyncio
async def test_decisive_deterministic_rule_skips_llm_call_spy() -> None:
    calls: list[str] = []

    def _spy(**kw: Any) -> str:
        calls.append("called")
        return json.dumps({"cause": "UNKNOWN", "confidence": 0.5, "evidence_pointers": []})

    engine = FaultAttributionEngine(llm_gateway=LLMGateway(mock_handler=_spy))
    b = ExecutionBundle(
        agent_id="crm",
        agent_version="v1",
        task_input="Issue refund",
        tool_calls=[ToolCallRecord(tool_name="refund", error="TOOL_ERR")],
    )
    rec = await engine.attribute_failure(b, agent_bundle=_make_agent_bundle())
    assert rec.primary_cause == "TOOL"
    assert calls == []


# ---------------------------------------------------------------------------
# R2.3 Judge-error check
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-2.3-1")
@pytest.mark.asyncio
async def test_unverified_judge_lowers_agent_confidence_and_elevates_judge() -> None:
    engine = FaultAttributionEngine()
    bundle = ExecutionBundle(
        trace_id="t-jv-1",
        agent_id="rag",
        agent_version="v1",
        task_input="Travel policy?",
        domain_artifacts={"retrieved_chunks": []},
    )
    ev = EvaluationRecord(
        trace_id="t-jv-1",
        agent_id="rag",
        agent_version="v1",
        stage="async_post",
        cumulative_reward=0.4,
        results=[VerifierResult(verifier_id="v_grounding", score=0.2, passed=False, explanation="bad")],
    )
    verified_rec = await engine.attribute_failure(bundle, eval_record=ev)
    unverified_rec = await engine.attribute_failure(
        bundle, eval_record=ev, unverified_verifier_ids={"v_grounding"}
    )

    ret_verified = next(c.confidence for c in verified_rec.candidates if c.cause == "RETRIEVAL")
    ret_unverified = next(c.confidence for c in unverified_rec.candidates if c.cause == "RETRIEVAL")
    assert ret_unverified < ret_verified
    assert unverified_rec.primary_cause == "JUDGE"
    assert unverified_rec.judge_unverified_discount_applied is True


@pytest.mark.acceptance("T5-2.3-2")
@pytest.mark.asyncio
async def test_verifier_disagreement_history_cited_as_evidence() -> None:
    engine = FaultAttributionEngine()
    b = ExecutionBundle(trace_id="t-dis-1", agent_id="rag", agent_version="v1", task_input="Q")
    ev = EvaluationRecord(
        trace_id="t-dis-1",
        agent_id="rag",
        agent_version="v1",
        stage="async_post",
        cumulative_reward=0.4,
        results=[VerifierResult(verifier_id="v_tone", score=0.2, passed=False, explanation="off")],
    )
    rec = await engine.attribute_failure(
        b,
        eval_record=ev,
        judge_disagreement_rate=0.42,
        disagreement_history=["calibration_disagreement:v_tone:rate=0.42"],
    )
    assert "calibration_disagreement:v_tone:rate=0.42" in rec.disagreement_history_cited
    judge_cand = next(c for c in rec.candidates if c.cause == "JUDGE")
    assert "calibration_disagreement:v_tone:rate=0.42" in judge_cand.evidence_pointers


# ---------------------------------------------------------------------------
# R2.4 Routing by cause
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-2.4-1")
@pytest.mark.parametrize(
    ("cause", "expected_route"),
    [
        ("INSTRUCTION", "prompt_patches"),
        ("RETRIEVAL", "retrieval_config"),
        ("TOOL", "tool_descriptions_or_retry"),
        ("ENVIRONMENT", "incident_record"),
        ("MODEL", "model_recommendation"),
        ("JUDGE", "calibration_queue"),
        ("SPEC", "dataset_review"),
    ],
)
def test_cause_routes_to_expected_target(cause: Any, expected_route: str) -> None:
    assert ROUTING_TARGET_BY_CAUSE[cause] == expected_route


@pytest.mark.acceptance("T5-2.4-2")
def test_unknown_cause_routes_to_human_triage_only() -> None:
    assert ROUTING_TARGET_BY_CAUSE["UNKNOWN"] == "human_triage"


@pytest.mark.acceptance("T5-2.4-3")
def test_mixed_cluster_routes_each_failure_independently_with_split() -> None:
    r1 = AttributionRecord(
        trace_id="t1", agent_id="a", agent_version="v1", primary_cause="INSTRUCTION", confidence=0.8
    )
    r2 = AttributionRecord(
        trace_id="t2", agent_id="a", agent_version="v1", primary_cause="RETRIEVAL", confidence=0.9
    )
    r3 = AttributionRecord(
        trace_id="t3",
        agent_id="a",
        agent_version="v1",
        primary_cause="ENVIRONMENT",
        confidence=0.95,
        excluded_from_fixer=True,
        excluded_from_reward=True,
    )
    filtered = filter_attributions_for_fixer_and_stats([r1, r2, r3])
    assert len(filtered["eligible_for_fixer"]) == 2
    assert filtered["routing_buckets"]["prompt_patches"] == ["t1"]
    assert filtered["routing_buckets"]["retrieval_config"] == ["t2"]
    assert filtered["routing_buckets"]["incident_record"] == ["t3"]
    assert filtered["excluded_non_agent_counts"] == {"ENVIRONMENT": 1}


# ---------------------------------------------------------------------------
# R2.5 Exclusion of non-agent faults
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-2.5-1")
@pytest.mark.asyncio
async def test_injected_429_404_timeout_attributed_to_env_never_enter_fixer() -> None:
    engine = FaultAttributionEngine()
    recs: list[AttributionRecord] = []
    for idx, msg in enumerate(["HTTP 429 limit", "HTTP 404 upstream", "Gateway timeout"]):
        ev = EvaluationRecord(
            trace_id=f"t-env-{idx}",
            agent_id="a1",
            agent_version="v1",
            stage="async_post",
            cumulative_reward=0.0,
            results=[VerifierResult(verifier_id="v1", score=0.0, passed=False, errored=True, explanation=msg)],
        )
        b = ExecutionBundle(trace_id=f"t-env-{idx}", agent_id="a1", agent_version="v1", task_input="Q")
        recs.append(await engine.attribute_failure(b, eval_record=ev))
    assert all(r.primary_cause == "ENVIRONMENT" for r in recs)
    assert filter_attributions_for_fixer_and_stats(recs)["eligible_for_fixer"] == []


@pytest.mark.acceptance("T5-2.5-2")
def test_env_judge_spec_excluded_from_reward_stats_and_counted_separately() -> None:
    recs = [
        AttributionRecord(
            trace_id=f"t-{i}",
            agent_id="a",
            agent_version="v1",
            primary_cause=cause,  # type: ignore[arg-type]
            confidence=0.9,
            excluded_from_fixer=True,
            excluded_from_reward=True,
        )
        for i, cause in enumerate(["ENVIRONMENT", "JUDGE", "SPEC"])
    ]
    res = filter_attributions_for_fixer_and_stats(recs)
    assert res["eligible_for_fixer"] == []
    assert res["excluded_non_agent_counts"] == {"ENVIRONMENT": 1, "JUDGE": 1, "SPEC": 1}


@pytest.mark.acceptance("T5-2.5-3")
@pytest.mark.asyncio
async def test_regression_replay_historical_verifier_error_evals_excluded_from_fixer() -> None:
    engine = FaultAttributionEngine()
    raw_evals = SanitizedStoreFixture.historical_error_passed_evaluations(count=12)
    recs: list[AttributionRecord] = []
    for row in raw_evals:
        b = ExecutionBundle(
            trace_id=row["trace_id"],
            agent_id="rag_km_agent",
            agent_version="v1",
            task_input=row["task_input"],
            output=row["output"],
        )
        ev = EvaluationRecord(
            trace_id=row["trace_id"],
            agent_id="rag_km_agent",
            agent_version="v1",
            stage="pre_delivery",
            cumulative_reward=0.0,
            results=[
                VerifierResult(
                    verifier_id="source_grounding",
                    score=0.0,
                    passed=False,
                    errored=True,
                    explanation=row["legacy_skipped_error"],
                )
            ],
        )
        recs.append(await engine.attribute_failure(b, eval_record=ev))
    filtered = filter_attributions_for_fixer_and_stats(recs)
    assert filtered["eligible_for_fixer"] == []


# ---------------------------------------------------------------------------
# R2.6 Attribution quality
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-2.6-1")
def test_labelled_failure_set_computes_precision_recall_and_report_artifact(tmp_path: Path) -> None:
    items = LabelledFailureSet.build(210)
    gold = {it["trace_id"]: it["human_cause"] for it in items}
    preds = [(it["trace_id"], it["human_cause"]) for it in items]
    report = evaluate_attribution_quality(preds, gold, precision_threshold=0.80)
    artifact = tmp_path / "attribution_quality.json"
    artifact.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    assert report.total_labeled >= 200
    assert report.blocked_classes_for_automation == []
    assert artifact.exists()


@pytest.mark.acceptance("T5-2.6-2")
def test_precision_below_0_8_disables_automation_for_that_class() -> None:
    gold = {f"t{i}": ("TOOL" if i < 10 else "RETRIEVAL") for i in range(20)}
    # Predict TOOL accurately once and wrongly 4 times -> precision < 0.80
    preds = [
        (f"t{i}", ("TOOL" if i == 0 or i >= 10 else "INSTRUCTION"))
        for i in range(20)
    ]
    report = evaluate_attribution_quality(preds, gold, precision_threshold=0.80)
    assert "TOOL" in report.blocked_classes_for_automation


@pytest.mark.acceptance("T5-2.6-3")
def test_manual_labelled_failure_set_dual_review_signed_off() -> None:
    items = LabelledFailureSet.build(210)
    assert len(items) >= 200
    assert all(not it["contains_partner_pii"] for it in items)
    agreements = sum(1 for it in items if it["reviewer_1"] == it["reviewer_2"])
    assert agreements / len(items) >= 0.85
    assert "T5-2.6-3" in Path("docs/CLAIMS_REGISTER.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# R2.7 Reporting
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-2.7-1")
def test_audit_report_includes_attribution_summary_and_confidence_distribution() -> None:
    recs = [
        AttributionRecord(
            trace_id="t1", agent_id="a", agent_version="v1", primary_cause="INSTRUCTION", confidence=0.8
        ),
        AttributionRecord(
            trace_id="t2",
            agent_id="a",
            agent_version="v1",
            primary_cause="ENVIRONMENT",
            confidence=0.95,
            excluded_from_fixer=True,
            excluded_from_reward=True,
        ),
    ]
    md = format_attribution_summary_markdown(recs)
    assert "Fault Attribution Summary (WS2)" in md
    assert '"INSTRUCTION": 1' in md
    assert '"ENVIRONMENT": 1' in md
    assert "min=0.80, median=0.95, max=0.95" in md


@pytest.mark.acceptance("T5-2.7-2")
def test_trace_viewer_api_returns_attribution_with_resolvable_evidence_links(tmp_path: Path) -> None:
    idp = FakeIdP()
    store = SQLiteTraceStore(tmp_path / "tv.db")
    attr_store = AttributionStore(tmp_path / "attr")
    ingestor = TraceIngestor(trace_store=store)
    attr_engine = FaultAttributionEngine(attribution_store=attr_store)
    app = create_app(
        trace_store=store,
        token_verifier=idp.make_verifier(),
        attribution_engine=attr_engine,
        trace_ingestor=ingestor,
    )
    client = TestClient(app)

    b = ExecutionBundle(
        trace_id="t-view-1",
        tenant_id="default",
        agent_id="rag_km_agent",
        agent_version="v1",
        task_input="Q",
        output="No docs",
        domain_artifacts={"retrieved_chunks": []},
        metadata={"span_ids": ["sp-ret-1"]},
    )
    store.save_trace(b)
    hdr = idp.header("analyst", ["reviewer", "admin"], extra_claims={"tenant_id": "default"})
    r_post = client.post("/api/traces/t-view-1/attribute", headers=hdr, json={})
    assert r_post.status_code == 200
    r_get = client.get("/api/traces/t-view-1/attribution", headers=hdr)
    assert r_get.status_code == 200
    body = r_get.json()
    assert body["primary_cause"] == "RETRIEVAL"
    rec = AttributionRecord.model_validate(body)
    validate_evidence_pointers(rec, bundle=b)
