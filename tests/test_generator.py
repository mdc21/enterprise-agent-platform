"""Tests for RAGGeneratorAgent, canonical AgentBundle loading, citations, and traces."""

from __future__ import annotations

from datetime import date

import pytest
import yaml

from agents.rag_km_agent.config import (
    DEFAULT_CORPUS_DIR,
    load_agent_bundle,
    parse_rag_domain_config,
)
from agents.rag_km_agent.embeddings import LocalHashEmbeddingProvider
from agents.rag_km_agent.generator import (
    ABSTENTION_PREFIX,
    LLMGenerationResult,
    RAGGeneratorAgent,
)
from agents.rag_km_agent.local_rag import LocalRAGEnvironment
from agents.rag_km_agent.models import RetrievalFilter


class FakeLLMBackend:
    """Deterministic mock LLM backend verifying prompt construction and response parsing."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[dict] = []

    def generate(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_output_tokens: int,
    ) -> LLMGenerationResult:
        self.calls.append(
            {
                "model": model,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            }
        )
        return LLMGenerationResult(
            text=self.reply,
            token_usage={"prompt_tokens": 320, "candidates_tokens": 64, "total_tokens": 384},
            cost_usd=0.00005,
        )


@pytest.fixture()
def rag_env() -> LocalRAGEnvironment:
    env = LocalRAGEnvironment(
        embedding_provider=LocalHashEmbeddingProvider(dimension=256),
        in_memory=True,
        collection_name="test_generator_km",
        reference_date=date(2026, 12, 12),
    )
    env.ingest_corpus(corpus_dir=DEFAULT_CORPUS_DIR, reset=True)
    return env


def test_load_v1_canonical_agent_bundle():
    bundle = load_agent_bundle("v1")
    raw_manifest = yaml.safe_load((bundle.bundle_dir / "manifest.yaml").read_text(encoding="utf-8"))
    domain_cfg = parse_rag_domain_config(bundle)

    assert bundle.manifest.agent_id == "rag_km_agent"
    assert bundle.manifest.version == "v1"
    assert (
        bundle.manifest.model_routing.generator_model
        == raw_manifest["model_routing"]["generator_model"]
    )
    assert domain_cfg.retrieval.include_deprecated is False
    assert "system.md" in bundle.prompts
    assert "Apex Cloud Corp" in bundle.prompts["system.md"]
    assert len(bundle.verifiers) == 5
    assert len(bundle.few_shots) >= 2


def test_generator_answer_emits_verified_citations_and_full_trace(rag_env: LocalRAGEnvironment):
    fake_llm = FakeLLMBackend(
        reply=(
            "Full-time employees receive a $750 annual ergonomic refresh stipend "
            "[HR-REMOTE-2026-v3]. Unretrieved hallucinations like [FAKE-DOC-2099-v9] "
            "should not resolve into verified citations."
        )
    )
    agent = RAGGeneratorAgent(rag_env=rag_env, version="v1", llm_backend=fake_llm)
    resp = agent.answer("What is the current ergonomic home office stipend?")

    assert not resp.abstained
    assert "HR-REMOTE-2026-v3" in resp.cited_doc_ids
    assert [c.doc_id for c in resp.citations] == ["HR-REMOTE-2026-v3"]
    assert resp.citations[0].status == "active"

    assert resp.trace.agent_version == "v1"
    assert resp.trace.model == agent.generator_model
    assert resp.trace.token_usage["total_tokens"] == 384
    assert resp.trace.retrieved_chunks
    assert len(fake_llm.calls) == 1
    assert "HR-REMOTE-2026-v3" in fake_llm.calls[0]["user_prompt"]


def test_generator_short_circuits_when_zero_chunks_retrieved(rag_env: LocalRAGEnvironment):
    fake_llm = FakeLLMBackend(reply="Should not be called")
    agent = RAGGeneratorAgent(rag_env=rag_env, version="v1", llm_backend=fake_llm)

    resp = agent.answer(
        "What is the acquisition price for Project Nebula?",
        filters=RetrievalFilter(tags=["ma"], max_access_level="internal"),
    )
    assert resp.abstained is True
    assert resp.answer.startswith(ABSTENTION_PREFIX)
    assert resp.citations == []
    assert len(fake_llm.calls) == 0


@pytest.mark.asyncio
async def test_generator_execute_bundle_emits_canonical_execution_bundle(
    rag_env: LocalRAGEnvironment,
):
    fake_llm = FakeLLMBackend(
        reply=f"{ABSTENTION_PREFIX} 401(k) matching is not covered in the retrieved policies."
    )
    agent = RAGGeneratorAgent(rag_env=rag_env, version="v1", llm_backend=fake_llm)
    exec_bundle = await agent.execute_bundle("What is the 401k employer matching percentage?")

    assert exec_bundle.agent_id == "rag_km_agent"
    assert exec_bundle.agent_version == "v1"
    assert exec_bundle.domain_artifacts["abstained"] is True
    assert len(exec_bundle.trajectory) == 3
    assert exec_bundle.tool_calls[0].tool_name == "search_knowledge_base"
