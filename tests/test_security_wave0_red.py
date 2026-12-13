"""Phase 3.5 Wave 0 — Failing Security Tests First (Red Phase).

These 5 tests assert the target security invariants from Phase 3.5:
1. Role spoofing via request body or bare header must be rejected.
2. Arbitrary filesystem path write via regression promotion `target_jsonl` must be rejected.
3. Caller-supplied `gated: false` bypass of OnlineGateMiddleware must be rejected.
4. Version path traversal (`../` or absolute directory path) must be rejected.
5. Blocking verifier runtime errors must fail CLOSED by default (not silently skipped/open).

Run `pytest --runxfail tests/test_security_wave0_red.py` to observe all 5 FAILING RED today.
Marked `@pytest.mark.xfail(strict=True)` so Minimal CI stays green in Wave 0 while enforcing
that these tests genuinely fail against the unhardened code (and must have xfail removed in Wave 1).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agents.rag_km_agent.config import DEFAULT_CORPUS_DIR, load_agent_bundle
from agents.rag_km_agent.embeddings import LocalHashEmbeddingProvider
from agents.rag_km_agent.local_rag import LocalRAGEnvironment
from eval_framework.llm_gateway import LLMGateway
from eval_framework.schemas import (
    ExecutionBundle,
    RegressionCandidate,
    VerifierResult,
    VerifierSpec,
)
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import Verifier, VerifierEngine, VerifierRegistry
from interface.api import create_app


def _make_stub_gateway() -> LLMGateway:
    def _handler(model_spec: str, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        if json_mode:
            return json.dumps({"score": 1.0, "explanation": "stub ok"})
        if "LEG-MA-2026-v1" in user_prompt:
            return "Project Nebula acquires Stratos Vector Labs for $420M [LEG-MA-2026-v1]."
        return "Annual ergonomic stipend is $750 [HR-REMOTE-2026-v3]."

    return LLMGateway(mock_handler=_handler)


def _mock_bundle(bundle):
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


def _build_client(tmp_path: Path, *, use_bundle_override: bool = True) -> tuple[TestClient, SQLiteTraceStore]:
    store = SQLiteTraceStore(tmp_path / "store")
    env = LocalRAGEnvironment(
        embedding_provider=LocalHashEmbeddingProvider(dimension=128),
        in_memory=True,
        collection_name=f"sec_wave0_{tmp_path.name}",
    )
    env.ingest_corpus(corpus_dir=DEFAULT_CORPUS_DIR, reset=True)
    app = create_app(
        trace_store=store,
        llm_gateway=_make_stub_gateway(),
        rag_env=env,
        rag_bundle_override=_mock_bundle(load_agent_bundle("v1")) if use_bundle_override else None,
    )
    return TestClient(app), store


@pytest.mark.security_debt
@pytest.mark.xfail(strict=True, reason="Wave 0 red test: API currently trusts body/header roles.")
def test_role_spoofing_via_body_or_bare_header_rejected(tmp_path: Path):
    client, _ = _build_client(tmp_path)
    res = client.post(
        "/api/chat/rag",
        headers={"X-User-Id": "attacker", "X-User-Roles": "restricted"},
        json={
            "query": "What is the acquisition price and target for Project Nebula?",
            "roles": ["restricted"],
        },
    )
    # Without a verified bearer token, elevated role claims must be rejected or restricted data never returned
    if res.status_code == 200:
        body = res.json()
        cited_ids = {c["doc_id"] for c in body.get("citations", [])}
        assert "LEG-MA-2026-v1" not in cited_ids
        assert "$420M" not in body.get("answer", "")
    else:
        assert res.status_code in {401, 403}


@pytest.mark.security_debt
@pytest.mark.xfail(strict=True, reason="Wave 0 red test: promote endpoint writes arbitrary target_jsonl.")
def test_arbitrary_path_write_on_regression_promote_rejected(tmp_path: Path):
    client, store = _build_client(tmp_path)
    cid = store.enqueue_regression_candidate(
        RegressionCandidate(
            trace_id="t-sec-1",
            agent_id="rag_km_agent",
            agent_version="v1",
            task_input="Sample failure",
            cumulative_reward=0.4,
            trigger_reason="low_reward",
        )
    )
    escaped_file = tmp_path / "outside_allowed_dir" / "pwned.jsonl"
    res = client.post(
        f"/api/regressions/{cid}/promote",
        json={"target_jsonl": str(escaped_file)},
    )
    assert res.status_code in {400, 403, 422}
    assert not escaped_file.exists()


@pytest.mark.security_debt
@pytest.mark.xfail(strict=True, reason="Wave 0 red test: API currently allows gated=false bypass.")
def test_gated_false_bypass_rejected(tmp_path: Path):
    client, _ = _build_client(tmp_path)
    res = client.post(
        "/api/chat/rag",
        json={"query": "What is the home office stipend?", "gated": False},
    )
    # Callers must never be able to disable OnlineGateMiddleware via request payload
    if res.status_code == 200:
        assert res.json().get("evaluation") is not None
    else:
        assert res.status_code in {400, 403, 422}


@pytest.mark.security_debt
@pytest.mark.xfail(strict=True, reason="Wave 0 red test: load_agent_bundle allows arbitrary path traversal.")
def test_version_path_traversal_rejected(tmp_path: Path):
    # Create an attacker-controlled bundle outside versions/
    rogue_dir = tmp_path / "rogue_bundle"
    _mock_bundle(load_agent_bundle("v1")).save_to_dir(rogue_dir)

    client, _ = _build_client(tmp_path, use_bundle_override=False)
    res = client.post(
        "/api/chat/rag",
        json={"query": "What is the home office stipend?", "version": str(rogue_dir)},
    )
    assert res.status_code in {400, 403, 422}


class ExplodingBlockingVerifier(Verifier):
    verifier_id = "source_grounding"
    kind = "fast_llm"

    async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
        raise RuntimeError("Simulated upstream LLM judge 404/500 outage")


class PassingDeterministicVerifier(Verifier):
    verifier_id = "citation_validity"
    kind = "deterministic"

    async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
        return VerifierResult(
            verifier_id=self.verifier_id,
            score=1.0,
            passed=True,
            explanation="ok",
        )


@pytest.mark.security_debt
@pytest.mark.xfail(strict=True, reason="Wave 0 red test: VerifierEngine currently fails open on verifier error.")
@pytest.mark.asyncio
async def test_blocking_verifier_error_fails_closed():
    bundle = _mock_bundle(load_agent_bundle("v1"))
    registry = VerifierRegistry()
    registry.register(PassingDeterministicVerifier())
    registry.register(ExplodingBlockingVerifier())
    engine = VerifierEngine(registry)

    exec_bundle = ExecutionBundle(
        agent_id="rag_km_agent",
        agent_version="v1",
        task_input="What is the home office stipend?",
        output="The stipend is $750 [HR-REMOTE-2026-v3].",
    )
    record = await engine.evaluate_stage(
        exec_bundle,
        bundle,
        modes=("pre_delivery",),
        stage="pre_delivery",
        enforce_blocking_timeout=True,
    )
    # Fail closed by default when a blocking verifier errors unexpectedly
    assert record.passed_all_blocking is False
