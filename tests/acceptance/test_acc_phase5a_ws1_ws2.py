"""Phase 5a Acceptance Tests — WS1 (Trace Ingestion & Interop) & WS2 (Fault Attribution)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agents.rag_km_agent.config import load_agent_bundle
from eval_framework.attribution import (
    TAXONOMY_V1,
    AttributionStore,
    FaultAttributionEngine,
    evaluate_attribution_quality,
    filter_attributions_for_fixer_and_stats,
)
from eval_framework.auth import TenantAPIKeyManager
from eval_framework.ingest import (
    SamplingBudgetConfig,
    TraceIngestor,
    assess_agent_capability,
    encode_otlp_protobuf_minimal,
    load_mapping_profiles,
    map_public_otel_trace_record,
    trace_to_benchmark_candidate,
)
from eval_framework.llm_gateway import CrossModelIsolationError
from eval_framework.schemas import (
    EvaluationRecord,
    ExecutionBundle,
    ToolCallRecord,
    VerifierResult,
    VerifierSpec,
)
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import Verifier, VerifierEngine, VerifierRegistry
from interface.api import create_app
from tests.fixtures import FakeIdP, ScriptedGateway


def _otlp_trace_for_profile(
    *,
    scope: str,
    trace_id: str,
    extra_attrs: dict[str, Any] | None = None,
    prompt: str = "What is the policy for bob@apexcloud.io?",
    output: str = "The remote stipend is $750.",
    error_msg: str | None = None,
) -> dict[str, Any]:
    attrs = {
        "gen_ai.agent.name": "partner_rag_agent",
        "gen_ai.agent.version": "v1",
        "gen_ai.prompt": prompt,
        "gen_ai.completion": output,
        "retrieval.documents": json.dumps([{"doc_id": "HR-1", "status": "ACTIVE"}]),
        "secret_internal_tag": "drop-or-redact-ssn-123-45-6789",
        **(extra_attrs or {}),
    }
    spans = [
        {
            "traceId": trace_id,
            "spanId": "1111111111111111",
            "name": "agent_turn",
            "startTimeUnixNano": 1_000_000_000,
            "endTimeUnixNano": 1_500_000_000,
            "attributes": attrs,
        },
        {
            "traceId": trace_id,
            "spanId": "2222222222222222",
            "name": "llm_call",
            "startTimeUnixNano": 1_050_000_000,
            "endTimeUnixNano": 1_250_000_000,
            "attributes": {
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": "groq/llama-3.1-8b-instant",
                "gen_ai.usage.input_tokens": 120,
                "gen_ai.usage.output_tokens": 45,
            },
        },
        {
            "traceId": trace_id,
            "spanId": "3333333333333333",
            "name": "tool_call",
            "startTimeUnixNano": 1_260_000_000,
            "endTimeUnixNano": 1_400_000_000,
            "status": {"code": 2 if error_msg else 1, **({"message": error_msg} if error_msg else {})},
            "attributes": {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "lookup_policy",
                "gen_ai.tool.call.arguments": json.dumps({"topic": "stipend"}),
                "gen_ai.tool.call.result": json.dumps({"ok": not error_msg}),
                **({"error.message": error_msg} if error_msg else {}),
            },
        },
    ]
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": {"service.name": "partner_rag_agent"}},
                "scopeSpans": [{"scope": {"name": scope}, "spans": spans}],
            }
        ]
    }


# ---------------------------------------------------------------------------
# Phase 5 WS1: Trace Ingestion & Interoperability (T5-WS1-1 .. T5-WS1-8)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-WS1-1")
def test_t5_ws1_1_otlp_receiver_enforces_tenant_api_key_auth(tmp_path: Path) -> None:
    idp = FakeIdP()
    key_mgr = TenantAPIKeyManager()
    key_a, _ = key_mgr.issue_key(tenant_id="tenant_a", scopes=["ingest:otlp"])
    client = TestClient(
        create_app(
            trace_store=SQLiteTraceStore(tmp_path / "s"),
            token_verifier=idp.make_verifier(),
            llm_gateway=ScriptedGateway(),
            api_key_manager=key_mgr,
        )
    )
    payload = _otlp_trace_for_profile(scope="langgraph", trace_id="a" * 32)
    assert client.post("/v1/traces", json=payload).status_code == 401
    assert client.post("/v1/traces", headers={"X-API-Key": "bad-key"}, json=payload).status_code == 401
    assert (
        client.post(
            "/v1/traces?tenant_id=tenant_b",
            headers={"X-API-Key": key_a},
            json=payload,
        ).status_code
        == 403
    )
    ok = client.post("/v1/traces", headers={"X-API-Key": key_a}, json=payload)
    assert ok.status_code == 200 and ok.json()["tenant_id"] == "tenant_a"
    assert ok.json()["ingested_count"] == 1


@pytest.mark.acceptance("T5-WS1-2")
@pytest.mark.asyncio
async def test_t5_ws1_2_otlp_http_json_and_protobuf_reconstruct_bundle(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "s")
    ing = TraceIngestor(trace_store=store)
    otlp_json = _otlp_trace_for_profile(scope="openai.agents", trace_id="b" * 32)
    pb_bytes = encode_otlp_protobuf_minimal(otlp_json)
    res = await ing.ingest_otlp_payload(
        pb_bytes,
        tenant_id="t1",
        content_type="application/x-protobuf",
    )
    assert len(res.bundles) == 1
    b = res.bundles[0]
    assert b.agent_id == "partner_rag_agent"
    assert b.token_usage["total_tokens"] == 165
    assert len(b.tool_calls) == 1 and b.tool_calls[0].tool_name == "lookup_policy"
    assert b.latency_ms == 500.0
    assert res.fidelity is not None and res.fidelity.semconv_version == "1.29.0"


@pytest.mark.acceptance("T5-WS1-3")
@pytest.mark.asyncio
async def test_t5_ws1_3_declarative_yaml_profiles_meet_95_pct_fidelity(tmp_path: Path) -> None:
    profiles = load_mapping_profiles()
    assert {"langgraph", "pydantic_ai", "crewai", "google_adk", "openai_genai_sdk"} <= set(
        profiles.keys()
    )
    fixtures = [
        ("langgraph", "langgraph", {"openinference.span.kind": "AGENT"}),
        ("pydantic_ai", "pydantic_ai", {"pydantic_ai.agent": "partner_rag_agent"}),
        ("crewai", "crewai", {"crewai.crew.id": "crew-1"}),
        ("google_adk", "google.adk", {"adk.agent.name": "partner_rag_agent"}),
        ("openai_genai_sdk", "opentelemetry.instrumentation.openai", {"gen_ai.system": "openai"}),
    ]
    store = SQLiteTraceStore(tmp_path / "s")
    ing = TraceIngestor(trace_store=store, profiles=profiles)
    for idx, (prof_name, scope, extra) in enumerate(fixtures):
        res = await ing.ingest_otlp_payload(
            _otlp_trace_for_profile(
                scope=scope,
                trace_id=f"{idx:032x}",
                extra_attrs=extra,
            ),
            tenant_id="t1",
        )
        assert res.fidelity is not None
        assert res.fidelity.profile_name == prof_name
        assert res.fidelity.fidelity_score >= 0.95


@pytest.mark.acceptance("T5-WS1-4")
@pytest.mark.asyncio
async def test_t5_ws1_4_idempotent_upsert_and_ingress_pii_redaction(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "s")
    ing = TraceIngestor(
        trace_store=store,
        attribute_allow_list_by_tenant={
            "strict_t": {
                "gen_ai.agent.name",
                "gen_ai.agent.version",
                "gen_ai.prompt",
                "gen_ai.completion",
                "gen_ai.operation.name",
                "gen_ai.tool.name",
                "retrieval.documents",
            }
        },
    )
    payload = _otlp_trace_for_profile(
        scope="langgraph",
        trace_id="c" * 32,
        prompt="Help bob@apexcloud.io with SSN 123-45-6789",
    )
    r1 = await ing.ingest_otlp_payload(payload, tenant_id="strict_t")
    r2 = await ing.ingest_otlp_payload(payload, tenant_id="strict_t")
    assert len(r1.bundles) == 1
    assert r2.skipped_duplicates == 1 and len(r2.bundles) == 0
    saved = await store.aget_trace(r1.bundles[0].trace_id)
    assert saved is not None
    assert "bob@apexcloud.io" not in saved.task_input and "123-45-6789" not in str(saved.model_dump())
    assert "[REDACTED_EMAIL]" in saved.task_input
    assert r1.fidelity is not None and r1.fidelity.dropped_disallowed_attributes >= 1


@pytest.mark.acceptance("T5-WS1-5")
@pytest.mark.asyncio
async def test_t5_ws1_5_budgeted_sampling_keeps_all_failures_and_caps_passing(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "s")
    ing = TraceIngestor(
        trace_store=store,
        sampling=SamplingBudgetConfig(max_passing_full_traces=1, passing_sample_rate=1.0),
    )
    spans = []
    for i in range(3):
        spans.extend(
            _otlp_trace_for_profile(
                scope="langgraph",
                trace_id=f"d{i:031x}",
                error_msg="tool boom" if i == 2 else None,
            )["resourceSpans"][0]["scopeSpans"][0]["spans"]
        )
    res = await ing.ingest_otlp_payload(
        {"resourceSpans": [{"scopeSpans": [{"scope": {"name": "langgraph"}, "spans": spans}]}]},
        tenant_id="t1",
    )
    assert len(res.bundles) == 3
    assert res.sampled_metadata_only == 1
    assert any(b.metadata.get("sampled_metadata_only") for b in res.bundles)
    failing = [b for b in res.bundles if any(tc.error for tc in b.tool_calls)]
    assert len(failing) == 1 and not failing[0].metadata.get("sampled_metadata_only")


@pytest.mark.acceptance("T5-WS1-6")
@pytest.mark.asyncio
async def test_t5_ws1_6_missing_requires_artifacts_reports_not_evaluatable(tmp_path: Path) -> None:
    class GroundingNeedsChunks(Verifier):
        verifier_id = "needs_chunks"
        kind = "deterministic"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            return VerifierResult(verifier_id="needs_chunks", score=1.0, passed=True, explanation="ok")

    vreg = VerifierRegistry()
    vreg.register(GroundingNeedsChunks())
    engine = VerifierEngine(vreg, trace_store=SQLiteTraceStore(tmp_path / "s"))
    b = load_agent_bundle("v1").model_copy(
        update={
            "verifiers": [
                VerifierSpec(
                    verifier_id="needs_chunks",
                    mode="pre_delivery",
                    kind="deterministic",
                    weight=1.0,
                    threshold=0.7,
                    requires_artifacts=["retrieved_chunks"],
                )
            ]
        }
    )
    eb = ExecutionBundle(agent_id="partner", agent_version="v1", task_input="q", output="a")
    rec = await engine.evaluate_stage(eb, b, modes=("pre_delivery",), stage="pre_delivery")
    res = rec.results[0]
    assert res.not_evaluatable is True
    assert res.skipped is False
    assert res.passed is False
    assert "retrieved_chunks" in res.explanation


@pytest.mark.acceptance("T5-WS1-7")
@pytest.mark.asyncio
async def test_t5_ws1_7_trace_to_dataset_candidate_and_capability_ladder(tmp_path: Path) -> None:
    eb = ExecutionBundle(
        agent_id="ext_agent",
        agent_version="v1",
        task_input="Approve policy",
        output="Done",
        domain_artifacts={"retrieved_chunks": [{"doc_id": "D1"}]},
    )
    cand = trace_to_benchmark_candidate(eb, expected_output="Done [D1]", environment_hints={"seed": 7})
    assert cand.domain_artifacts["expected_hint"] == "Done [D1]"

    l1 = assess_agent_capability("ext_agent", has_traces=True, has_verifier_specs=True)
    assert l1.capability_level == "L1" and "L3_verify" in l1.disabled_features
    l4 = assess_agent_capability(
        "rag_km_agent",
        has_traces=True,
        has_verifier_specs=True,
        has_bundle_repo=True,
        has_environment_adapter=True,
        has_datasets=True,
        has_routing_integration=True,
    )
    assert l4.capability_level == "L4"


@pytest.mark.acceptance("T5-WS1-8")
@pytest.mark.asyncio
async def test_t5_ws1_8_trace_file_importer_and_public_dataset_mapper(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "s")
    ing = TraceIngestor(trace_store=store)
    public_rec = {
        "trace_id": "pub-exgentic-001",
        "agent_id": "tau_retail_agent",
        "framework": "gen_ai",
        "spans": [
            {
                "span_id": "1",
                "name": "agent_turn",
                "attributes": {
                    "gen_ai.prompt": "Return order #12 for alice@example.com",
                    "gen_ai.completion": "Order #12 refunded.",
                },
            }
        ],
    }
    otlp_file = tmp_path / "public_traces.json"
    otlp_file.write_text(json.dumps(map_public_otel_trace_record(public_rec)), encoding="utf-8")
    res = await ing.ingest_trace_file(otlp_file, tenant_id="partner_1")
    assert len(res.bundles) == 1
    assert res.bundles[0].source_file_digest is not None
    assert "[REDACTED_EMAIL]" in res.bundles[0].task_input


# ---------------------------------------------------------------------------
# Phase 5 WS2: Fault Attribution (T5-WS2-1 .. T5-WS2-5)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-WS2-1")
@pytest.mark.asyncio
async def test_t5_ws2_1_attribution_record_stores_ranked_causes_and_pointers(tmp_path: Path) -> None:
    astore = AttributionStore(tmp_path / "attr")
    eng = FaultAttributionEngine(attribution_store=astore)
    eb = ExecutionBundle(
        agent_id="it_crm_agent",
        agent_version="v1",
        task_input="Refund",
        output="Err",
        tool_calls=[ToolCallRecord(tool_name="issue_refund", error="Invalid invoice_id format")],
        metadata={"span_ids": ["sp-1"]},
    )
    rec = await eng.attribute_failure(eb)
    assert rec.primary_cause == "TOOL"
    assert rec.method_used == "deterministic"
    assert "tool:issue_refund" in rec.candidates[0].evidence_pointers
    assert astore.get(eb.trace_id) is not None


@pytest.mark.acceptance("T5-WS2-2")
@pytest.mark.asyncio
async def test_t5_ws2_2_infra_429_404_excluded_from_fixer_and_reward(tmp_path: Path) -> None:
    eng = FaultAttributionEngine(attribution_store=AttributionStore(tmp_path / "a"))
    eb_env = ExecutionBundle(agent_id="rag_km_agent", agent_version="v1", task_input="q", output="")
    ev_429 = EvaluationRecord(
        trace_id=eb_env.trace_id,
        agent_id="rag_km_agent",
        agent_version="v1",
        stage="offline_full",
        cumulative_reward=0.0,
        results=[
            VerifierResult(
                verifier_id="source_grounding",
                score=0.0,
                passed=False,
                errored=True,
                explanation="groq HTTP 429 rate limit exceeded",
            )
        ],
    )
    r_env = await eng.attribute_failure(eb_env, eval_record=ev_429)
    assert r_env.primary_cause == "ENVIRONMENT"
    assert r_env.excluded_from_fixer is True and r_env.excluded_from_reward is True
    routed = filter_attributions_for_fixer_and_stats([r_env])
    assert routed["eligible_for_fixer"] == []
    assert routed["excluded_non_agent_counts"]["ENVIRONMENT"] == 1


@pytest.mark.acceptance("T5-WS2-3")
@pytest.mark.asyncio
async def test_t5_ws2_3_counterfactual_replay_with_gold_context_attributes_retrieval() -> None:
    eng = FaultAttributionEngine()
    eb = ExecutionBundle(agent_id="rag_km_agent", agent_version="v1", task_input="Stipend?", output="Unknown")

    async def _gold_replay(bundle: ExecutionBundle, overrides: dict[str, Any]) -> bool:
        return "gold_chunks" in overrides and bool(bundle.task_input)

    rec = await eng.attribute_failure(
        eb,
        counterfactual_runner=_gold_replay,
        gold_overrides={"gold_chunks": [{"doc_id": "HR-REMOTE-2026-v3"}]},
    )
    assert rec.primary_cause == "RETRIEVAL"
    assert rec.method_used == "counterfactual"


@pytest.mark.acceptance("T5-WS2-4")
@pytest.mark.asyncio
async def test_t5_ws2_4_attribution_llm_isolation_and_unverified_judge_discount() -> None:
    b = load_agent_bundle("v1")
    same_family_b = b.model_copy(
        update={
            "manifest": b.manifest.model_copy(
                update={
                    "model_routing": b.manifest.model_routing.model_copy(
                        update={"attribution_model": b.manifest.model_routing.generator_model}
                    )
                }
            )
        }
    )
    eng = FaultAttributionEngine(llm_gateway=ScriptedGateway())
    eb = ExecutionBundle(agent_id="rag_km_agent", agent_version="v1", task_input="q", output="wrong")
    with pytest.raises(CrossModelIsolationError):
        await eng.attribute_failure(eb, agent_bundle=same_family_b)

    iso_b = b.model_copy(
        update={
            "manifest": b.manifest.model_copy(
                update={
                    "model_routing": b.manifest.model_routing.model_copy(
                        update={
                            "generator_model": "ollama/llama3.1:8b",
                            "fast_judge_model": "gemini/gemini-3.5-flash-lite",
                            "cross_model_judge_model": "groq/qwen-2.5-32b",
                            "attribution_model": "mock/claude-attr",
                        }
                    )
                }
            )
        }
    )
    eng_iso = FaultAttributionEngine(
        llm_gateway=ScriptedGateway(
            lambda *_: json.dumps(
                {"cause": "INSTRUCTION", "confidence": 0.90, "evidence_pointers": ["out:1"], "rationale": "Tone"}
            )
        )
    )
    ev = EvaluationRecord(
        trace_id=eb.trace_id,
        agent_id="rag_km_agent",
        agent_version="v1",
        stage="offline_full",
        cumulative_reward=0.4,
        results=[VerifierResult(verifier_id="source_grounding", score=0.4, passed=False, explanation="bad")],
    )
    rec = await eng_iso.attribute_failure(
        eb,
        eval_record=ev,
        agent_bundle=iso_b,
        unverified_verifier_ids={"source_grounding"},
    )
    assert rec.judge_unverified_discount_applied is True
    assert rec.primary_cause == "JUDGE" and rec.excluded_from_fixer is True


@pytest.mark.acceptance("T5-WS2-5")
def test_t5_ws2_5_200_labeled_failures_precision_recall_and_automation_gate() -> None:
    preds: list[tuple[str, Any]] = []
    gold: dict[str, Any] = {}
    classes = [c for c in TAXONOMY_V1 if c != "UNKNOWN"]
    for i in range(210):
        c = classes[i % len(classes)]
        tid = f"fail_{i:03d}"
        gold[tid] = c
        # Make SPEC intentionally noisy (<0.80 precision) while others meet >=0.80
        if c == "INSTRUCTION" and i % 2 == 0:
            preds.append((tid, "SPEC"))
        else:
            preds.append((tid, c))

    rep = evaluate_attribution_quality(preds, gold, precision_threshold=0.80)
    assert rep.total_labeled >= 200
    assert rep.per_class["INSTRUCTION"].precision >= 0.80
    assert "SPEC" in rep.blocked_classes_for_automation
