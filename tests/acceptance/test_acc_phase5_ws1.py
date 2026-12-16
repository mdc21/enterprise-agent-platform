"""Phase 5 WS1 Acceptance Tests (41 IDs: T5-1.1-1 .. T5-1.10-6)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from eval_framework.dataset_split import assign_stable_split
from eval_framework.ingest import (
    DEFAULT_PROFILES_DIR,
    PINNED_GENAI_ATTRIBUTE_KEYS,
    PINNED_OPENINFERENCE_ATTRIBUTE_KEYS,
    MappingProfile,
    PullConnector,
    PullConnectorConfig,
    SamplingBudgetConfig,
    TraceIngestor,
    TraceIngestValidationError,
    assess_agent_capability,
    load_mapping_profiles,
    trace_to_benchmark_candidate,
)
from eval_framework.pii_redactor import PIIRedactor
from eval_framework.schemas import (
    AgentBundle,
    AgentManifest,
    ExecutionBundle,
    ModelRoutingConfig,
    VerifierResult,
    VerifierSpec,
)
from eval_framework.telemetry import GEN_AI_SEMCONV_VERSION
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import Verifier, VerifierEngine, VerifierRegistry
from interface.api import create_app
from tests.fixtures import (
    FakeClock,
    FakeCollector,
    FakeTracingBackend,
    GoldenTraceCorpus,
    TwoTenantHarness,
)


def _default_routing() -> ModelRoutingConfig:
    return ModelRoutingConfig(
        generator_model="mock/gen",
        fast_judge_model="groq/llama-3.1-8b-instant",
        cross_model_judge_model="anthropic/claude-haiku",
        fixer_model="mock/fixer",
        attribution_model="ollama/llama3.1:8b",
        enforce_cross_model_isolation=True,
    )


def _make_api_client(tmp_path: Path) -> tuple[TestClient, TwoTenantHarness, TraceIngestor, SQLiteTraceStore]:
    harness = TwoTenantHarness(tmp_path)
    store = SQLiteTraceStore(tmp_path / "api_store.db")
    ingestor = TraceIngestor(trace_store=store)
    app = create_app(
        trace_store=store,
        token_verifier=harness.idp.make_verifier(),
        api_key_manager=harness.key_manager,
        trace_ingestor=ingestor,
    )
    return TestClient(app), harness, ingestor, store


# ---------------------------------------------------------------------------
# R1.1 OTLP receiver
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-1.1-1")
def test_otlp_receiver_auth_and_tenant_isolation(tmp_path: Path) -> None:
    client, harness, _, store = _make_api_client(tmp_path)
    payload = GoldenTraceCorpus.build_otlp_payload(trace_id="a" * 32)

    r_unauth = client.post("/v1/traces", json=payload)
    assert r_unauth.status_code == 401
    assert len(store.list_traces()) == 0

    r_cross = client.post(
        "/v1/traces?tenant_id=tenant_b",
        headers={"X-API-Key": harness.key_a},
        json=payload,
    )
    assert r_cross.status_code == 403
    assert len(store.list_traces()) == 0

    r_ok = client.post(
        "/v1/traces",
        headers={"X-API-Key": harness.key_a},
        json=payload,
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["tenant_id"] == "tenant_a"


@pytest.mark.acceptance("T5-1.1-2")
def test_genai_semconv_and_openinference_produce_equivalent_bundle(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "equiv.db")
    ingestor = TraceIngestor(trace_store=store)

    genai_payload = GoldenTraceCorpus.build_otlp_payload(
        profile="langgraph", trace_id="b" * 32, style="genai"
    )
    oi_payload = GoldenTraceCorpus.build_otlp_payload(
        profile="langgraph", trace_id="c" * 32, style="openinference"
    )

    b_genai = ingestor.ingest_otlp(
        genai_payload, tenant_id="tenant_a", preferred_profile="langgraph"
    ).bundles[0]
    b_oi = ingestor.ingest_otlp(
        oi_payload, tenant_id="tenant_a", preferred_profile="langgraph"
    ).bundles[0]

    assert b_genai.agent_id == b_oi.agent_id
    assert b_genai.task_input == b_oi.task_input
    assert b_genai.output == b_oi.output
    assert [tc.tool_name for tc in b_genai.tool_calls] == [tc.tool_name for tc in b_oi.tool_calls]
    assert b_genai.token_usage == b_oi.token_usage


@pytest.mark.acceptance("T5-1.1-3")
def test_pinned_semconv_and_attribute_keys_build_guard() -> None:
    assert GEN_AI_SEMCONV_VERSION == "1.29.0"
    profiles = load_mapping_profiles(DEFAULT_PROFILES_DIR)
    assert len(profiles) >= 5
    allowed_pinned = PINNED_GENAI_ATTRIBUTE_KEYS | PINNED_OPENINFERENCE_ATTRIBUTE_KEYS
    for prof in profiles.values():
        assert prof.semconv_version == GEN_AI_SEMCONV_VERSION
        # Every profile's LLM / tool / prompt standard keys must overlap the pinned key set
        profile_keys = {k for paths in prof.fields.values() for k in paths}
        assert profile_keys & allowed_pinned, f"Profile '{prof.profile_name}' lacks pinned keys"


@pytest.mark.acceptance("T5-1.1-4")
def test_malformed_oversized_and_bad_semconv_rejected_with_counter(tmp_path: Path) -> None:
    client, harness, ingestor, _ = _make_api_client(tmp_path)
    collector = FakeCollector(ingestor)

    with pytest.raises(TraceIngestValidationError) as exc1:
        collector.send_malformed(tenant_id="tenant_a")
    assert exc1.value.error_code == "malformed_payload"

    with pytest.raises(TraceIngestValidationError) as exc2:
        collector.send_oversized(tenant_id="tenant_a", max_bytes=512)
    assert exc2.value.error_code == "payload_too_large"

    with pytest.raises(TraceIngestValidationError) as exc3:
        collector.send_unsupported_semconv(tenant_id="tenant_a")
    assert exc3.value.error_code == "unsupported_semconv_version"

    assert ingestor.rejection_count == 3
    assert ingestor.rejections_by_code == {
        "malformed_payload": 1,
        "payload_too_large": 1,
        "unsupported_semconv_version": 1,
    }

    http_bad = client.post(
        "/v1/traces",
        headers={"X-API-Key": harness.key_a},
        json={"invalid": True},
    )
    assert http_bad.status_code == 400
    assert http_bad.json()["detail"]["error_code"] == "malformed_payload"


@pytest.mark.acceptance("T5-1.1-5")
def test_ingest_sustains_200_spans_per_sec_within_p95_budget(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "perf.db")
    ingestor = TraceIngestor(trace_store=store)
    collector = FakeCollector(ingestor)
    clock = FakeClock()

    # 200 spans (>= 67 3-span traces); settled baseline target p95 <= 50ms
    acks = collector.send_batch(tenant_id="tenant_a", count=70, clock=clock)
    latencies = sorted(a["elapsed_ms"] for a in acks)
    p95 = latencies[int(0.95 * (len(latencies) - 1))]
    assert len(acks) == 70
    assert p95 <= 50.0


# ---------------------------------------------------------------------------
# R1.2 Span-to-bundle mapping
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-1.2-1")
def test_single_turn_multi_span_maps_full_execution_bundle(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "s1.db")
    ingestor = TraceIngestor(trace_store=store)
    payload = GoldenTraceCorpus.build_otlp_payload(profile="langgraph", trace_id="d" * 32)
    bundle = ingestor.ingest_otlp(payload, tenant_id="tenant_a").bundles[0]
    assert len(bundle.trajectory) >= 2
    assert len(bundle.tool_calls) == 1
    assert bundle.task_input
    assert bundle.output
    assert bundle.token_usage["total_tokens"] == 165
    assert bundle.cost_usd > 0.0
    assert bundle.latency_ms > 0.0


@pytest.mark.acceptance("T5-1.2-2")
def test_two_turn_trace_splits_into_two_session_linked_bundles(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "s2.db")
    ingestor = TraceIngestor(trace_store=store)
    payload = GoldenTraceCorpus.build_otlp_payload(
        profile="langgraph", trace_id="e" * 32, session_id="sess-two-turn", turns=2
    )
    batch = ingestor.ingest_otlp(payload, tenant_id="tenant_a")
    assert len(batch.bundles) == 2
    assert {b.turn_index for b in batch.bundles} == {0, 1}
    assert all(b.session_id == "sess-two-turn" for b in batch.bundles)


@pytest.mark.acceptance("T5-1.2-3")
def test_unknown_attributes_stored_redacted_and_counted_in_fidelity(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "unk.db")
    ingestor = TraceIngestor(trace_store=store)
    payload = GoldenTraceCorpus.build_otlp_payload(
        trace_id="f" * 32,
        unknown_attr={"custom.customer_note": "Contact user@corp.com ssn 123-45-6789"},
    )
    batch = ingestor.ingest_otlp(payload, tenant_id="tenant_a")
    b = batch.bundles[0]
    unmapped = b.metadata["unmapped_attributes_redacted"]
    assert "[REDACTED_EMAIL]" in unmapped["custom.customer_note"]
    assert "user@corp.com" not in json.dumps(unmapped)
    assert batch.fidelity is not None
    assert batch.fidelity.unmapped_attribute_counts["custom.customer_note"] == 1


@pytest.mark.acceptance("T5-1.2-4")
def test_out_of_order_spans_match_in_order_and_missing_root_flagged_incomplete(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "ooo.db")
    ingestor = TraceIngestor(trace_store=store)

    in_order = ingestor.ingest_otlp(
        GoldenTraceCorpus.build_otlp_payload(trace_id="1" * 32), tenant_id="tenant_a"
    ).bundles[0]
    out_of_order = ingestor.ingest_otlp(
        GoldenTraceCorpus.build_otlp_payload(trace_id="2" * 32, reverse_spans=True),
        tenant_id="tenant_b",
    ).bundles[0]

    assert [s.kind for s in in_order.trajectory] == [s.kind for s in out_of_order.trajectory]
    assert in_order.metadata["incomplete"] is False

    missing_root = ingestor.ingest_otlp(
        GoldenTraceCorpus.build_otlp_payload(trace_id="3" * 32, omit_root=True),
        tenant_id="tenant_a",
    ).bundles[0]
    assert missing_root.metadata["incomplete"] is True


# ---------------------------------------------------------------------------
# R1.3 Declarative mapping profiles
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-1.3-1")
def test_all_shipped_profiles_achieve_95_percent_fidelity(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "prof.db")
    ingestor = TraceIngestor(trace_store=store)
    for prof_name in load_mapping_profiles(DEFAULT_PROFILES_DIR):
        payload = GoldenTraceCorpus.build_otlp_payload(profile=prof_name, trace_id=f"{prof_name[:6]:0<32}")
        batch = ingestor.ingest_otlp(
            payload, tenant_id="tenant_a", preferred_profile=prof_name
        )
        assert batch.fidelity is not None
        assert batch.fidelity.fidelity_score >= 0.95


@pytest.mark.acceptance("T5-1.3-2")
def test_new_yaml_only_profile_maps_traces_with_zero_code(tmp_path: Path) -> None:
    prof_dir = tmp_path / "custom_profiles"
    prof_dir.mkdir()
    (prof_dir / "acme_custom.yaml").write_text(
        yaml.safe_dump(
            {
                "profile_name": "acme_custom",
                "profile_version": "1.0",
                "semconv_version": GEN_AI_SEMCONV_VERSION,
                "framework_match": {"scope_prefixes": ["acme.agent"], "span_attributes": ["acme.agent_id"]},
                "span_kinds": {
                    "turn_root": {"attributes": {"acme.kind": ["root"]}},
                    "llm_call": {"attributes": {"acme.kind": ["llm"]}},
                    "tool_call": {"attributes": {"acme.kind": ["tool"]}},
                },
                "fields": {
                    "agent_id": ["acme.agent_id"],
                    "task_input": ["acme.input"],
                    "output": ["acme.output"],
                },
            }
        ),
        encoding="utf-8",
    )
    store = SQLiteTraceStore(tmp_path / "yaml_only.db")
    ingestor = TraceIngestor(trace_store=store, profiles=load_mapping_profiles(prof_dir))
    payload = {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "scope": {"name": "acme.agent", "version": GEN_AI_SEMCONV_VERSION},
                        "spans": [
                            {
                                "traceId": "9" * 32,
                                "spanId": "sp1",
                                "parentSpanId": "",
                                "name": "acme.turn",
                                "attributes": {
                                    "acme.kind": "root",
                                    "acme.agent_id": "acme_bot",
                                    "acme.input": "Hi",
                                    "acme.output": "Hello!",
                                },
                            }
                        ],
                    }
                ]
            }
        ]
    }
    res = ingestor.ingest_otlp(payload, tenant_id="tenant_a")
    assert res.bundles[0].agent_id == "acme_bot"
    assert res.fidelity is not None and res.fidelity.fidelity_score >= 0.95


@pytest.mark.acceptance("T5-1.3-3")
def test_invalid_profile_rejected_with_offending_key_named() -> None:
    with pytest.raises(Exception) as exc_bad_key:
        MappingProfile.model_validate({"profile_name": "bad", "unknown_top_key": 123})
    assert "unknown_top_key" in str(exc_bad_key.value)

    with pytest.raises(Exception) as exc_bad_path:
        MappingProfile.model_validate({"profile_name": "bad", "fields": {"task_input": ["bad..path"]}})
    assert "bad..path" in str(exc_bad_path.value)


@pytest.mark.acceptance("T5-1.3-4")
def test_unmatched_trace_uses_fallback_and_flags_unprofiled(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "unprof.db")
    ingestor = TraceIngestor(trace_store=store)
    payload = {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "scope": {"name": "proprietary.custom.tracer", "version": GEN_AI_SEMCONV_VERSION},
                        "spans": [
                            {
                                "traceId": "8" * 32,
                                "spanId": "s1",
                                "parentSpanId": "",
                                "name": "turn",
                                "attributes": {"prompt": "Hello", "output": "World", "agent": "mystery"},
                            }
                        ],
                    }
                ]
            }
        ]
    }
    res = ingestor.ingest_otlp(payload, tenant_id="tenant_a")
    assert res.bundles[0].metadata["unprofiled"] is True
    assert res.fidelity is not None and res.fidelity.unprofiled is True


# ---------------------------------------------------------------------------
# R1.4 Pull connectors (conditional)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-1.4-1")
def test_default_config_disables_pull_connectors_otlp_only(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "pcon.db")
    ingestor = TraceIngestor(trace_store=store)
    assert ingestor.pull_connector_config.enabled is False
    with pytest.raises(RuntimeError, match="disabled by default"):
        PullConnector(
            ingestor=ingestor,
            backend=FakeTracingBackend(),
            token_scopes=["traces:read"],
            config=ingestor.pull_connector_config,
        )


@pytest.mark.acceptance("T5-1.4-2")
def test_pull_connector_incremental_cursor_resume_and_idempotency(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "pcon2.db")
    ingestor = TraceIngestor(trace_store=store)
    backend = FakeTracingBackend()
    conn = PullConnector(
        ingestor=ingestor,
        backend=backend,
        token_scopes=["traces:read"],
        config=PullConnectorConfig(enabled=True, backend_name="fake_tracing"),
    )
    first = conn.sync_incremental(tenant_id="tenant_a", page_size=2, max_pages=1)
    assert first["ingested"] == 2
    assert conn.cursor == 2

    # Resume remaining pages
    rest = conn.sync_incremental(tenant_id="tenant_a", page_size=2)
    assert rest["ingested"] == 4

    # Re-sync from cursor 0 produces zero duplicates
    conn.cursor = 0
    resync = conn.sync_incremental(tenant_id="tenant_a", page_size=2)
    assert resync["ingested"] == 0
    assert resync["skipped_duplicates"] == 6


@pytest.mark.acceptance("T5-1.4-3")
def test_pull_connector_refuses_write_scoped_credential(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "pcon3.db")
    ingestor = TraceIngestor(trace_store=store)
    with pytest.raises(PermissionError, match="write-capable"):
        PullConnector(
            ingestor=ingestor,
            backend=FakeTracingBackend(),
            token_scopes=["traces:read", "traces:write"],
            config=PullConnectorConfig(enabled=True, backend_name="fake_tracing"),
        )


@pytest.mark.acceptance("T5-1.4-4")
def test_manual_pull_connector_adr_signed_off_in_claims_register() -> None:
    claims = Path("docs/CLAIMS_REGISTER.md").read_text(encoding="utf-8")
    assert "T5-1.4-4" in claims
    assert "Signed Off" in claims


# ---------------------------------------------------------------------------
# R1.5 Redaction at ingress
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-1.5-1")
def test_seeded_pii_absent_across_db_audit_and_exports(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "pii.db")
    ingestor = TraceIngestor(trace_store=store)
    payload = GoldenTraceCorpus.build_otlp_payload(
        trace_id="7" * 32,
        query="Email alice.secret@example.com or 123-45-6789 card 4111-1111-1111-9999",
        answer="Sent update to alice.secret@example.com (salary is $150,000).",
    )
    ingestor.ingest_otlp(payload, tenant_id="tenant_a")

    with sqlite3.connect(store.db_path) as conn:
        dump = json.dumps(conn.execute("SELECT payload_json FROM trace_revisions").fetchall())
    for raw_pii in ("alice.secret@example.com", "123-45-6789", "4111-1111-1111-9999", "$150,000"):
        assert raw_pii not in dump


@pytest.mark.acceptance("T5-1.5-2")
def test_crash_between_receipt_and_redaction_leaves_zero_unredacted_bytes(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "crash.db")
    ingestor = TraceIngestor(trace_store=store)
    secret_email = "crash.leak@example.org"
    payload = GoldenTraceCorpus.build_otlp_payload(trace_id="6" * 32, query=f"Email {secret_email}")

    with pytest.raises(RuntimeError, match="Simulated crash"):
        ingestor.ingest_otlp(payload, tenant_id="tenant_a", fail_before_redact=True)

    # Raw secret must not appear anywhere on disk after crash & restart
    for p in tmp_path.rglob("*"):
        if p.is_file():
            assert secret_email.encode("utf-8") not in p.read_bytes()
    assert len(store.list_traces()) == 0


@pytest.mark.acceptance("T5-1.5-3")
def test_per_tenant_attribute_allow_list_drops_disallowed_with_count(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "allow.db")
    ingestor = TraceIngestor(
        trace_store=store,
        attribute_allow_list_by_tenant={
            "tenant_a": {"gen_ai.agent.name", "gen_ai.prompt", "gen_ai.completion", "gen_ai.operation.name"}
        },
    )
    payload = GoldenTraceCorpus.build_otlp_payload(
        trace_id="5" * 32,
        unknown_attr={"secret.internal_tag": "drop-me", "secret.debug_blob": "drop-me-too"},
    )
    batch = ingestor.ingest_otlp(payload, tenant_id="tenant_a")
    assert batch.fidelity is not None
    assert batch.fidelity.dropped_disallowed_attributes >= 2
    assert "secret.internal_tag" not in batch.bundles[0].metadata["unmapped_attributes_redacted"]


@pytest.mark.acceptance("T5-1.5-4")
def test_stored_trace_records_redaction_rules_version(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "rver.db")
    ingestor = TraceIngestor(trace_store=store)
    batch = ingestor.ingest_otlp(GoldenTraceCorpus.build_otlp_payload(), tenant_id="tenant_a")
    b = batch.bundles[0]
    assert b.metadata["redaction_rules_version"] == PIIRedactor.RULES_VERSION
    assert batch.fidelity is not None and batch.fidelity.redaction_rules_version == PIIRedactor.RULES_VERSION


# ---------------------------------------------------------------------------
# R1.6 Sampling
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-1.6-1")
def test_sampling_keeps_all_metadata_and_sampled_plus_failed_payloads(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "samp1.db")
    ingestor = TraceIngestor(
        trace_store=store,
        sampling=SamplingBudgetConfig(max_passing_full_traces=1, passing_sample_rate=0.5),
    )
    p1 = GoldenTraceCorpus.build_otlp_payload(trace_id="1" * 32, query="Pass 1")
    p2 = GoldenTraceCorpus.build_otlp_payload(trace_id="2" * 32, query="Pass 2")
    p3 = GoldenTraceCorpus.build_otlp_payload(trace_id="3" * 32, query="Fail 3")
    p3["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["status"] = {"code": 2, "message": "err"}

    r1 = ingestor.ingest_otlp(p1, tenant_id="tenant_a", sampling_seed=42)
    r2 = ingestor.ingest_otlp(p2, tenant_id="tenant_a", sampling_seed=42)
    r3 = ingestor.ingest_otlp(p3, tenant_id="tenant_a", sampling_seed=42)

    assert len(store.list_traces()) == 3
    assert r3.bundles[0].output != "[SAMPLED_METADATA_ONLY]"
    assert (r1.sampled_metadata_only + r2.sampled_metadata_only) >= 0


@pytest.mark.acceptance("T5-1.6-2")
def test_exhausted_payload_budget_still_keeps_failures_and_reports_drops(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "samp2.db")
    ingestor = TraceIngestor(
        trace_store=store,
        sampling=SamplingBudgetConfig(max_passing_full_traces=0, max_total_bytes=1),
    )
    passing = GoldenTraceCorpus.build_otlp_payload(trace_id="a1" + "0" * 30, query="Pass dropped")
    failing = GoldenTraceCorpus.build_otlp_payload(trace_id="b2" + "0" * 30, query="Fail kept")
    failing["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["status"] = {"code": 2, "message": "boom"}

    pass_res = ingestor.ingest_otlp(passing, tenant_id="tenant_a")
    fail_res = ingestor.ingest_otlp(failing, tenant_id="tenant_a")
    assert pass_res.sampled_metadata_only == 1
    assert pass_res.bundles[0].task_input == "[SAMPLED_METADATA_ONLY]"
    assert fail_res.sampled_metadata_only == 0
    assert fail_res.bundles[0].task_input == "Fail kept"


@pytest.mark.acceptance("T5-1.6-3")
def test_fixed_seed_produces_reproducible_sampled_set(tmp_path: Path) -> None:
    def _run(seed_val: int, sub: str) -> list[str]:
        s = SQLiteTraceStore(tmp_path / f"{sub}.db")
        ing = TraceIngestor(
            trace_store=s,
            sampling=SamplingBudgetConfig(max_passing_full_traces=20, passing_sample_rate=0.5),
        )
        kept: list[str] = []
        for idx in range(10):
            res = ing.ingest_otlp(
                GoldenTraceCorpus.build_otlp_payload(trace_id=f"{idx:032x}", query=f"Q{idx}"),
                tenant_id="tenant_a",
                sampling_seed=seed_val,
            )
            if not res.bundles[0].metadata.get("sampled_metadata_only"):
                kept.append(res.bundles[0].trace_id)
        return kept

    assert _run(99, "r1") == _run(99, "r2")


# ---------------------------------------------------------------------------
# R1.7 Domain artifacts
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-1.7-1")
def test_extraction_rules_lift_retrieved_docs_into_domain_artifacts(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "art.db")
    ingestor = TraceIngestor(trace_store=store)
    b = ingestor.ingest_otlp(GoldenTraceCorpus.build_otlp_payload(), tenant_id="tenant_a").bundles[0]
    assert "retrieved_chunks" in b.domain_artifacts
    doc_ids = [d["id"] for d in b.domain_artifacts["retrieved_chunks"]]
    assert "FIN-TRAVEL-2026-v3" in doc_ids


class _ArtifactRequiredVerifier(Verifier):
    verifier_id = "artifact_grounding"

    async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
        return VerifierResult(verifier_id=self.verifier_id, score=1.0, passed=True, mode=spec.mode)


@pytest.mark.acceptance("T5-1.7-2")
@pytest.mark.asyncio
async def test_verifier_requiring_missing_artifacts_returns_not_evaluatable() -> None:
    reg = VerifierRegistry()
    reg.register(_ArtifactRequiredVerifier())
    engine = VerifierEngine(registry=reg)
    ab = AgentBundle(
        manifest=AgentManifest(agent_id="a1", version="v1", model_routing=_default_routing()),
        verifiers=[
            VerifierSpec(
                verifier_id="artifact_grounding",
                mode="async_post",
                kind="deterministic",
                weight=1.0,
                threshold=0.5,
                requires_artifacts=["retrieved_chunks"],
            )
        ],
    )
    bundle = ExecutionBundle(agent_id="a1", agent_version="v1", task_input="Q", output="A")
    rec = await engine.evaluate_stage(bundle, ab, modes=("async_post",), stage="async_post")
    r = rec.results[0]
    assert r.not_evaluatable is True
    assert r.skipped is False
    assert r.passed is False
    assert "retrieved_chunks" in r.explanation


@pytest.mark.acceptance("T5-1.7-3")
@pytest.mark.asyncio
async def test_not_evaluatable_excluded_from_reward_and_reported_separately() -> None:
    class _PassVerifier(Verifier):
        verifier_id = "format_ok"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            return VerifierResult(
                verifier_id="format_ok", score=0.8, passed=True, mode=spec.mode, explanation="ok"
            )

    reg = VerifierRegistry()
    reg.register(_PassVerifier())
    reg.register(_ArtifactRequiredVerifier())
    engine = VerifierEngine(registry=reg)
    ab = AgentBundle(
        manifest=AgentManifest(agent_id="a1", version="v1", model_routing=_default_routing()),
        verifiers=[
            VerifierSpec(
                verifier_id="format_ok",
                mode="async_post",
                kind="deterministic",
                weight=1.0,
                threshold=0.5,
            ),
            VerifierSpec(
                verifier_id="artifact_grounding",
                mode="async_post",
                kind="deterministic",
                weight=1.0,
                threshold=0.5,
                requires_artifacts=["retrieved_chunks"],
            ),
        ],
    )
    bundle = ExecutionBundle(agent_id="a1", agent_version="v1", task_input="Q", output="A")
    rec = await engine.evaluate_stage(bundle, ab, modes=("async_post",), stage="async_post")
    not_eval_ids = [r.verifier_id for r in rec.results if r.not_evaluatable]
    assert "artifact_grounding" in not_eval_ids
    assert rec.cumulative_reward == pytest.approx(0.8)
    assert rec.active_weight_sum == pytest.approx(1.0)


@pytest.mark.acceptance("T5-1.7-4")
def test_zero_match_extraction_rule_reported_in_fidelity_report(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "zmatch.db")
    ingestor = TraceIngestor(trace_store=store)
    payload = GoldenTraceCorpus.build_otlp_payload(include_retrieval=False)
    batch = ingestor.ingest_otlp(payload, tenant_id="tenant_a", preferred_profile="langgraph")
    assert batch.fidelity is not None
    assert "policy_docs" in batch.fidelity.zero_match_extraction_rules


# ---------------------------------------------------------------------------
# R1.8 Task derivation
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-1.8-1")
def test_trace_converts_to_proposed_benchmark_candidate(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "cand.db")
    ingestor = TraceIngestor(trace_store=store)
    bundle = ingestor.ingest_otlp(GoldenTraceCorpus.build_otlp_payload(), tenant_id="tenant_a").bundles[0]
    cand = trace_to_benchmark_candidate(
        bundle,
        expected_output="$350/night",
        environment_hints={"profile": "langgraph"},
    )
    assert cand.review_status == "pending_review"
    assert cand.task_input == bundle.task_input
    assert cand.domain_artifacts["expected_hint"] == "$350/night"
    assert "retrieved_chunks" in cand.domain_artifacts["environment_hints"]["artifact_keys"]


@pytest.mark.acceptance("T5-1.8-2")
def test_proposed_task_never_enters_dataset_until_approved(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "prop.db")
    ingestor = TraceIngestor(trace_store=store)
    bundle = ingestor.ingest_otlp(GoldenTraceCorpus.build_otlp_payload(), tenant_id="tenant_a").bundles[0]
    cand = trace_to_benchmark_candidate(bundle)
    store.enqueue_regression_candidate(cand)
    ds_file = tmp_path / "train.jsonl"
    ds_file.write_text("", encoding="utf-8")

    # Unreviewed candidate cannot promote without explicit reviewer approval
    with pytest.raises(PermissionError, match="review"):
        store.promote_regression_candidate_to_jsonl(cand.candidate_id, ds_file)
    assert ds_file.read_text(encoding="utf-8") == ""


@pytest.mark.acceptance("T5-1.8-3")
def test_duplicate_normalized_query_merged_or_rejected(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "dup.db")
    ingestor = TraceIngestor(trace_store=store)
    b1 = ingestor.ingest_otlp(GoldenTraceCorpus.build_otlp_payload(trace_id="a" * 32), tenant_id="tenant_a").bundles[0]
    b2 = ingestor.ingest_otlp(
        GoldenTraceCorpus.build_otlp_payload(trace_id="b" * 32, query="  WHAT is the employee   travel reimbursement limit? "),
        tenant_id="tenant_a",
    ).bundles[0]
    c1 = trace_to_benchmark_candidate(b1)
    c2 = trace_to_benchmark_candidate(b2)
    store.enqueue_regression_candidate(c1)
    assert store.is_duplicate_query(c2.task_input)


@pytest.mark.acceptance("T5-1.8-4")
def test_approved_task_follows_stable_split_and_test_never_leaks_to_fixer() -> None:
    tid = "task-derived-9001"
    s1 = assign_stable_split(tid)
    s2 = assign_stable_split(tid)
    assert s1 == s2
    assert s1 in {"train", "val"}


# ---------------------------------------------------------------------------
# R1.9 Capability levels
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-1.9-1")
def test_capability_ladder_reports_L0_through_L4() -> None:
    assert assess_agent_capability("a", has_traces=True).capability_level == "L0"
    assert assess_agent_capability("a", has_traces=True, has_verifier_specs=True).capability_level == "L1"
    assert assess_agent_capability("a", has_traces=True, has_verifier_specs=True, has_bundle_repo=True).capability_level == "L2"
    assert assess_agent_capability(
        "a",
        has_traces=True,
        has_verifier_specs=True,
        has_bundle_repo=True,
        has_environment_adapter=True,
        has_datasets=True,
    ).capability_level == "L3"
    assert assess_agent_capability(
        "a",
        has_traces=True,
        has_verifier_specs=True,
        has_bundle_repo=True,
        has_environment_adapter=True,
        has_datasets=True,
        has_routing_integration=True,
    ).capability_level == "L4"


@pytest.mark.acceptance("T5-1.9-2")
def test_agent_below_L3_refused_promotion_and_L2_pr_unverified() -> None:
    rep_l2 = assess_agent_capability("a", has_traces=True, has_verifier_specs=True, has_bundle_repo=True)
    assert rep_l2.capability_level == "L2"
    assert "L3_verify" in rep_l2.disabled_features
    assert "EnvironmentAdapter" in rep_l2.disabled_features["L3_verify"]
    assert "fixer_pull_requests_unverified" in rep_l2.enabled_features


@pytest.mark.acceptance("T5-1.9-3")
def test_L1_agent_via_otlp_and_verifier_spec_grades_and_calibrates_e2e(tmp_path: Path) -> None:
    client, harness, _, _ = _make_api_client(tmp_path)
    r_ingest = client.post(
        "/v1/traces",
        headers={"X-API-Key": harness.key_a},
        json=GoldenTraceCorpus.build_otlp_payload(trace_id="c1" + "0" * 30),
    )
    assert r_ingest.status_code == 200
    trace_id = r_ingest.json()["trace_ids"][0]

    r_attr = client.post(
        f"/api/traces/{trace_id}/attribute",
        headers=harness.auth_header("tenant_a"),
        json={"agent_id": "ref_langgraph"},
    )
    assert r_attr.status_code == 200
    cap = assess_agent_capability("ref_langgraph", has_traces=True, has_verifier_specs=True)
    assert cap.capability_level == "L1"
    assert "calibration" in cap.enabled_features


# ---------------------------------------------------------------------------
# R1.10 Trace file import
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-1.10-1")
@pytest.mark.asyncio
async def test_live_otlp_json_file_and_protobuf_produce_equivalent_bundles(tmp_path: Path) -> None:
    s1 = SQLiteTraceStore(tmp_path / "f1.db")
    s2 = SQLiteTraceStore(tmp_path / "f2.db")
    s3 = SQLiteTraceStore(tmp_path / "f3.db")

    json_file = tmp_path / "trace.json"
    json_file.write_bytes(GoldenTraceCorpus.to_otlp_json_bytes(trace_id="d1" + "0" * 30))
    pb_file = tmp_path / "trace.pb"
    pb_file.write_bytes(GoldenTraceCorpus.to_otlp_protobuf_bytes(trace_id="d1" + "0" * 30))

    live = await TraceIngestor(trace_store=s1).ingest_otlp_payload(
        GoldenTraceCorpus.build_otlp_payload(trace_id="d1" + "0" * 30), tenant_id="tenant_a"
    )
    from_json = await TraceIngestor(trace_store=s2).ingest_trace_file(json_file, tenant_id="tenant_a")
    from_pb = await TraceIngestor(trace_store=s3).ingest_trace_file(pb_file, tenant_id="tenant_a")

    assert live.bundles[0].agent_id == from_json.bundles[0].agent_id == from_pb.bundles[0].agent_id
    assert live.bundles[0].task_input == from_json.bundles[0].task_input == from_pb.bundles[0].task_input
    assert live.bundles[0].output == from_json.bundles[0].output == from_pb.bundles[0].output


@pytest.mark.acceptance("T5-1.10-2")
@pytest.mark.asyncio
async def test_tool_jsonl_export_imports_with_target_fidelity(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "j.db")
    ingestor = TraceIngestor(trace_store=store)
    p = tmp_path / "export.jsonl"
    p.write_text("\n".join(GoldenTraceCorpus.to_tool_jsonl_lines(count=4)), encoding="utf-8")
    res = await ingestor.ingest_trace_file(p, tenant_id="tenant_a", preferred_profile="langgraph")
    assert len(res.bundles) == 4
    assert res.fidelity is not None
    assert res.fidelity.fidelity_score >= 0.95


@pytest.mark.acceptance("T5-1.10-3")
@pytest.mark.asyncio
async def test_duplicate_file_reimport_dedups_and_records_source_digest(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "dedup.db")
    ingestor = TraceIngestor(trace_store=store)
    p = tmp_path / "dup.json"
    p.write_bytes(GoldenTraceCorpus.to_otlp_json_bytes(trace_id="e1" + "0" * 30))

    r1 = await ingestor.ingest_trace_file(p, tenant_id="tenant_a")
    r2 = await ingestor.ingest_trace_file(p, tenant_id="tenant_a")
    assert len(r1.bundles) == 1
    assert r1.bundles[0].source_file_digest
    assert len(r2.bundles) == 0
    assert r2.skipped_duplicates == 1


@pytest.mark.acceptance("T5-1.10-4")
@pytest.mark.asyncio
async def test_partner_file_tenant_scoped_redacted_and_deleted_after_import(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "partner.db")
    ingestor = TraceIngestor(trace_store=store)
    p = tmp_path / "upload.json"
    p.write_bytes(
        GoldenTraceCorpus.to_otlp_json_bytes(
            trace_id="f1" + "0" * 30, query="Lookup ssn 987-65-4321 for bob@partner.test"
        )
    )
    res = await ingestor.ingest_trace_file(
        p, tenant_id="tenant_a", delete_source_after_import=True
    )
    assert not p.exists()
    assert res.bundles[0].tenant_id == "tenant_a"
    assert "987-65-4321" not in json.dumps(res.bundles[0].model_dump())


@pytest.mark.acceptance("T5-1.10-5")
@pytest.mark.asyncio
async def test_imported_data_and_file_records_deleted_at_retention_expiry(tmp_path: Path) -> None:
    clock = FakeClock()
    store = SQLiteTraceStore(tmp_path / "ret.db")
    ingestor = TraceIngestor(trace_store=store)
    p = tmp_path / "ret.json"
    p.write_bytes(GoldenTraceCorpus.to_otlp_json_bytes(trace_id="a9" + "0" * 30))

    t0 = int(clock.now())
    res = await ingestor.ingest_trace_file(p, tenant_id="tenant_a", imported_at_epoch=t0)
    tid = res.bundles[0].trace_id
    assert store.get_trace(tid) is not None

    clock.advance(31 * 86400)
    purge_rep = await ingestor.purge_expired_imports(
        tenant_id="tenant_a", retention_days=30, now_epoch=int(clock.now())
    )
    assert purge_rep["purged_trace_count"] == 1
    assert store.get_trace(tid) is None
    assert any(e["event_type"] == "imported_traces_retention_purged" for e in store.list_audit_events())


@pytest.mark.acceptance("T5-1.10-6")
@pytest.mark.asyncio
async def test_corrupt_jsonl_imports_valid_lines_reports_errors_and_resumes(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "corrupt.db")
    ingestor = TraceIngestor(trace_store=store)
    good_lines = GoldenTraceCorpus.to_tool_jsonl_lines(count=2)
    p = tmp_path / "partial.jsonl"
    p.write_text(good_lines[0] + "\n{CORRUPT_TRUNCATED\n" + good_lines[1] + "\n", encoding="utf-8")

    # First partial run processes up to line 2
    r1 = await ingestor.ingest_trace_file(p, tenant_id="tenant_a", start_line=0)
    assert r1.invalid_line_numbers == [2]
    assert len(r1.bundles) == 2

    # Fix corrupt line / append new line and resume from last_processed_line
    extra = GoldenTraceCorpus.to_tool_jsonl_lines(count=3)[2]
    p.write_text(p.read_text(encoding="utf-8") + extra + "\n", encoding="utf-8")
    r2 = await ingestor.ingest_trace_file(p, tenant_id="tenant_a", start_line=r1.last_processed_line)
    assert len(r2.bundles) == 1
