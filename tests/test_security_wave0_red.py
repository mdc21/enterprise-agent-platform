"""Phase 3.5 Wave 0 -> Wave 1 Security Regression Suite (ALL 5 NOW GREEN).

Verifies all 5 security & fail-closed invariants:
1. Role spoofing via request body or bare header is rejected / ignored.
2. Arbitrary filesystem path write via regression promotion `target_jsonl` is rejected.
3. Caller-supplied `gated: false` bypass of OnlineGateMiddleware is rejected.
4. Version path traversal (`../` or absolute directory path) is rejected.
5. Blocking verifier runtime errors fail CLOSED by default (not silently skipped/open).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agents.rag_km_agent.config import DEFAULT_CORPUS_DIR, load_agent_bundle
from agents.rag_km_agent.embeddings import LocalHashEmbeddingProvider
from agents.rag_km_agent.local_rag import LocalRAGEnvironment
from eval_framework.auth import TokenVerifier, issue_hs256_token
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

TEST_JWT_SECRET = "wave1-test-jwt-secret-key-32bytes"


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


def _auth_header(sub: str, roles: list[str]) -> dict[str, str]:
    tok = issue_hs256_token(sub=sub, roles=roles, secret=TEST_JWT_SECRET)
    return {"Authorization": f"Bearer {tok}"}


def _build_client(
    tmp_path: Path, *, use_bundle_override: bool = True
) -> tuple[TestClient, SQLiteTraceStore]:
    store = SQLiteTraceStore(tmp_path / "store")
    env = LocalRAGEnvironment(
        embedding_provider=LocalHashEmbeddingProvider(dimension=128),
        in_memory=True,
        collection_name=f"sec_wave1_{tmp_path.name}",
    )
    env.ingest_corpus(corpus_dir=DEFAULT_CORPUS_DIR, reset=True)
    app = create_app(
        trace_store=store,
        llm_gateway=_make_stub_gateway(),
        rag_env=env,
        rag_bundle_override=_mock_bundle(load_agent_bundle("v1")) if use_bundle_override else None,
        token_verifier=TokenVerifier(hs256_secret=TEST_JWT_SECRET),
    )
    return TestClient(app), store


def test_role_spoofing_via_body_or_bare_header_rejected(tmp_path: Path):
    client, _ = _build_client(tmp_path)

    # 1. No bearer token -> 401
    res_unauth = client.post(
        "/api/chat/rag",
        headers={"X-User-Id": "attacker", "X-User-Roles": "restricted"},
        json={"query": "What is the acquisition price and target for Project Nebula?"},
    )
    assert res_unauth.status_code == 401

    # 2. Verified `internal` token attempting body role spoofing -> 422 (extra="forbid")
    res_body_spoof = client.post(
        "/api/chat/rag",
        headers=_auth_header("emp_1", ["internal"]),
        json={
            "query": "What is the acquisition price and target for Project Nebula?",
            "roles": ["restricted"],
        },
    )
    assert res_body_spoof.status_code == 422

    # 3. Verified `internal` token sending bare X-User-Roles: restricted -> header ignored, no leak
    res_header_spoof = client.post(
        "/api/chat/rag",
        headers={**_auth_header("emp_1", ["internal"]), "X-User-Roles": "restricted"},
        json={"query": "What is the acquisition price and target for Project Nebula?"},
    )
    assert res_header_spoof.status_code == 200
    body = res_header_spoof.json()
    cited_ids = {c["doc_id"] for c in body.get("citations", [])}
    assert "LEG-MA-2026-v1" not in cited_ids
    assert "$420M" not in body.get("answer", "")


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
        headers=_auth_header("rev_1", ["reviewer"]),
        json={"target_jsonl": str(escaped_file)},
    )
    assert res.status_code in {400, 403, 422}
    assert not escaped_file.exists()


def test_gated_false_bypass_rejected(tmp_path: Path):
    client, _ = _build_client(tmp_path)
    res = client.post(
        "/api/chat/rag",
        headers=_auth_header("emp_1", ["internal"]),
        json={"query": "What is the home office stipend?", "gated": False},
    )
    assert res.status_code in {400, 403, 422}


def test_version_path_traversal_rejected(tmp_path: Path):
    rogue_dir = tmp_path / "rogue_bundle"
    _mock_bundle(load_agent_bundle("v1")).save_to_dir(rogue_dir)

    client, _ = _build_client(tmp_path, use_bundle_override=False)
    for bad_version in (str(rogue_dir), "../v1", "v1/../../etc"):
        res = client.post(
            "/api/chat/rag",
            headers=_auth_header("emp_1", ["internal"]),
            json={"query": "What is the home office stipend?", "version": bad_version},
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
    assert record.passed_all_blocking is False
    assert record.assurance_level == "failed_closed"
    assert exec_bundle.assurance_level == "failed_closed"
    assert record.has_verifier_errors is True
    err_res = next(r for r in record.results if r.verifier_id == "source_grounding")
    assert err_res.errored is True
    assert err_res.skipped is False
    assert err_res.reason_code == "VERIFIER_ERROR"
