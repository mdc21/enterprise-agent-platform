"""Tests for FastAPI Gateway & Trace Viewer UI under interface/api.py."""

from __future__ import annotations

import json
import random
from pathlib import Path

from fastapi.testclient import TestClient

from agents.it_crm_agent.config import load_it_crm_bundle
from agents.rag_km_agent.config import DEFAULT_CORPUS_DIR, load_agent_bundle
from agents.rag_km_agent.embeddings import LocalHashEmbeddingProvider
from agents.rag_km_agent.local_rag import LocalRAGEnvironment
from eval_framework.llm_gateway import LLMGateway
from eval_framework.trace_store import SQLiteTraceStore
from interface.api import create_app


def _make_gateway() -> LLMGateway:
    def _handler(model_spec: str, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        low_sys = system_prompt.lower()
        if json_mode and "grounding" in low_sys:
            return json.dumps({"score": 0.95, "explanation": "Grounded."})
        if json_mode and "recency" in low_sys:
            return json.dumps({"score": 1.0, "explanation": "Active policy used."})
        if json_mode and ("completeness" in low_sys or "operations verifier" in low_sys):
            return json.dumps({"score": 0.95, "explanation": "Complete."})
        if json_mode and "it & crm" in low_sys:
            if "1200" in user_prompt:
                return json.dumps(
                    {
                        "actions": [
                            {
                                "tool_name": "issue_refund",
                                "arguments": {
                                    "ticket_id": "TKT-1002",
                                    "invoice_id": "INV-9002",
                                    "amount_usd": 1200,
                                },
                            }
                        ],
                        "summary": "Requested $1200 refund.",
                    }
                )
            return json.dumps(
                {
                    "actions": [
                        {"tool_name": "lookup_ticket", "arguments": {"ticket_id": "TKT-1001"}}
                    ],
                    "summary": "Checked ticket TKT-1001.",
                }
            )
        return "Employees receive a $750 annual ergonomic refresh stipend [HR-REMOTE-2026-v3]."

    return LLMGateway(mock_handler=_handler)


def _mock_routing(bundle):
    return bundle.model_copy(
        update={
            "manifest": bundle.manifest.model_copy(
                update={
                    "calibration_sample_rate": 1.0,
                    "model_routing": bundle.manifest.model_routing.model_copy(
                        update={
                            "generator_model": "mock/gen_alpha",
                            "fast_judge_model": "mock/judge_beta",
                            "cross_model_judge_model": "mock/judge_beta",
                            "fixer_model": "mock/judge_beta",
                        }
                    ),
                }
            )
        }
    )


def test_fastapi_gateway_rag_it_crm_traces_regressions_and_calibration(tmp_path: Path):
    store = SQLiteTraceStore(tmp_path / "eval_store", rng=random.Random(1))
    env = LocalRAGEnvironment(
        embedding_provider=LocalHashEmbeddingProvider(dimension=128),
        in_memory=True,
        collection_name="test_api_rag",
    )
    env.ingest_corpus(corpus_dir=DEFAULT_CORPUS_DIR, reset=True)

    app = create_app(
        trace_store=store,
        llm_gateway=_make_gateway(),
        rag_env=env,
        rag_bundle_override=_mock_routing(load_agent_bundle("v1")),
        it_crm_bundle_override=_mock_routing(load_it_crm_bundle("v1")),
    )
    client = TestClient(app)

    # 1. UI & Health & Agents
    ui_res = client.get("/")
    assert ui_res.status_code == 200
    assert "Enterprise Self-Healing Agentic Platform" in ui_res.text

    agents_res = client.get("/api/agents")
    assert agents_res.status_code == 200
    agent_ids = {a["agent_id"] for a in agents_res.json()["agents"]}
    assert agent_ids == {"rag_km_agent", "it_crm_agent"}

    # 2. Online Gated RAG Chat (with PII to verify automatic redaction in persisted trace)
    rag_res = client.post(
        "/api/chat/rag",
        headers={"X-User-Id": "alice", "X-User-Roles": "internal"},
        json={"query": "Email alice@apexcloud.io about the home office stipend"},
    )
    assert rag_res.status_code == 200
    rag_body = rag_res.json()
    assert rag_body["fallback_triggered"] is False
    assert rag_body["evaluation"]["cumulative_reward"] >= 0.9

    # 3. Trace Detail verifies PII redaction & full evaluation payload
    detail = client.get(f"/api/traces/{rag_body['trace_id']}").json()
    assert "[REDACTED_EMAIL]" in detail["trace"]["task_input"]
    assert len(detail["evaluations"]) >= 2  # pre_delivery + async_post

    # 4. IT/CRM over-limit refund triggers Hook 1 HITL + Regression Queue
    crm_res = client.post(
        "/api/agents/it-crm/run",
        json={"query": "Issue $1200 refund on TKT-1002", "roles": ["support_tier2"]},
    )
    assert crm_res.status_code == 200
    crm_body = crm_res.json()
    assert crm_body["hitl_escalated"] is True
    assert crm_body["final_env_state"]["refunds"] == []

    # 5. Regression Candidate Queue + Promote to JSONL
    reg_res = client.get("/api/regressions").json()
    assert len(reg_res["candidates"]) >= 1
    cand_id = reg_res["candidates"][0]["candidate_id"]
    promote_res = client.post(
        f"/api/regressions/{cand_id}/promote",
        json={"target_jsonl": str(tmp_path / "promoted_failures.jsonl")},
    )
    assert promote_res.status_code == 200
    assert (tmp_path / "promoted_failures.jsonl").exists()

    # 6. Human Calibration Queue + Review + Agreement
    cal_res = client.get("/api/calibration?status=pending").json()
    assert len(cal_res["items"]) >= 1
    audit_id = cal_res["items"][0]["audit_id"]
    rev_res = client.post(
        f"/api/calibration/{audit_id}/review",
        json={"human_scores": {"source_grounding": 1.0}, "reviewer_notes": "Accurate."},
    )
    assert rev_res.status_code == 200
    assert rev_res.json()["item"]["status"] == "reviewed"

    # 7. Audit events endpoint
    audit_events = client.get("/api/audit-events?limit=20").json()
    assert len(audit_events["events"]) >= 4
