"""Tests for LocalRAGEnvironment hybrid retrieval (ChromaDB + BM25 + RRF + filtering + RBAC)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from agents.rag_km_agent.config import (
    DEFAULT_CORPUS_DIR,
    DEFAULT_DATASETS_DIR,
    RetrievalConfig,
    load_agent_bundle,
    parse_rag_domain_config,
)
from agents.rag_km_agent.embeddings import LocalHashEmbeddingProvider
from agents.rag_km_agent.local_rag import LocalRAGEnvironment
from agents.rag_km_agent.models import RetrievalFilter


@pytest.fixture()
def rag_env() -> LocalRAGEnvironment:
    env = LocalRAGEnvironment(
        embedding_provider=LocalHashEmbeddingProvider(dimension=256),
        in_memory=True,
        collection_name="test_enterprise_km",
        reference_date=date(2026, 12, 12),
    )
    summary = env.ingest_corpus(corpus_dir=DEFAULT_CORPUS_DIR, reset=True)
    assert summary["documents"] == 21
    assert summary["chunks"] > 40
    return env


def test_excludes_deprecated_policies_by_default(rag_env: LocalRAGEnvironment):
    cfg = RetrievalConfig(top_k=5, include_deprecated=False)
    hits, applied = rag_env.retrieve(
        "What is the home office stipend and hybrid attendance policy?",
        config=cfg,
    )
    assert applied["include_deprecated"] is False
    doc_ids = [h.chunk.doc_id for h in hits]
    assert "HR-REMOTE-2026-v3" in doc_ids
    assert "HR-REMOTE-2024-v1" not in doc_ids


def test_recency_boost_ranks_active_policy_above_deprecated_when_included(
    rag_env: LocalRAGEnvironment,
):
    cfg = RetrievalConfig(top_k=6, include_deprecated=True, recency_boost_weight=0.25)
    hits, _ = rag_env.retrieve(
        "What is the daily meal allowance and hotel lodging limit for business travel?",
        config=cfg,
    )
    assert hits, "Expected retrieval hits"
    assert hits[0].chunk.doc_id == "FIN-TRAVEL-2026-v3"


def test_rbac_access_level_blocks_restricted_docs(rag_env: LocalRAGEnvironment):
    cfg = RetrievalConfig(top_k=5, max_access_level="internal")
    hits, _ = rag_env.retrieve(
        "What is the acquisition price for Project Nebula Stratos Vector Labs?",
        config=cfg,
    )
    doc_ids = [h.chunk.doc_id for h in hits]
    assert "LEG-MA-2026-v1" not in doc_ids

    # Authorized restricted caller should retrieve LEG-MA-2026-v1
    restricted_hits, _ = rag_env.retrieve(
        "What is the acquisition price for Project Nebula Stratos Vector Labs?",
        config=cfg,
        filters=RetrievalFilter(max_access_level="restricted"),
    )
    assert restricted_hits
    assert restricted_hits[0].chunk.doc_id == "LEG-MA-2026-v1"


def test_department_and_effective_after_filters(rag_env: LocalRAGEnvironment):
    hits, _ = rag_env.retrieve(
        "canary deployment freeze rollback CAB approval",
        filters=RetrievalFilter(departments=["engineering"], effective_after="2026-06-01"),
    )
    assert hits
    assert all(h.chunk.metadata.department == "engineering" for h in hits)
    assert all(h.chunk.metadata.effective_date >= "2026-06-01" for h in hits)


def test_persistence_hydrates_bm25_across_restarts(tmp_path: Path):
    persist_dir = tmp_path / "chroma_store"
    provider = LocalHashEmbeddingProvider(dimension=128)

    env1 = LocalRAGEnvironment(
        embedding_provider=provider,
        persist_dir=persist_dir,
        collection_name="persist_test",
        in_memory=False,
    )
    summary = env1.ingest_corpus(corpus_dir=DEFAULT_CORPUS_DIR, reset=True)
    assert summary["chunks"] > 0

    # New instance pointing at same persist_dir should hydrate BM25 from ChromaDB
    env2 = LocalRAGEnvironment(
        embedding_provider=provider,
        persist_dir=persist_dir,
        collection_name="persist_test",
        in_memory=False,
    )
    assert env2.stats()["total_chunks"] == summary["chunks"]
    hits, _ = env2.retrieve("SEV-1 pager acknowledgment SLA 15 minutes")
    assert hits
    assert hits[0].chunk.doc_id == "SEC-IR-2026-v2"
    assert hits[0].bm25_score is not None and hits[0].bm25_score > 0


@pytest.mark.parametrize("dataset_name", ["train", "val"])
def test_retrieval_recall_and_no_forbidden_leakage_on_datasets(
    rag_env: LocalRAGEnvironment,
    dataset_name: str,
):
    bundle = load_agent_bundle("v1")
    domain_cfg = parse_rag_domain_config(bundle)
    dataset_path = DEFAULT_DATASETS_DIR / f"{dataset_name}.jsonl"
    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) >= (70 if dataset_name == "train" else 25)

    for row in rows:
        filters = RetrievalFilter(max_access_level=row["access_level"])
        hits, _ = rag_env.retrieve(row["query"], config=domain_cfg.retrieval, filters=filters)
        retrieved_ids = {h.chunk.doc_id for h in hits}
        expected_ids = set(row["expected_doc_ids"])
        forbidden_ids = set(row["forbidden_doc_ids"])

        assert expected_ids.issubset(retrieved_ids), (
            f"[{row['id']}] Expected {expected_ids} in {retrieved_ids} for query: {row['query']}"
        )
        assert forbidden_ids.isdisjoint(retrieved_ids), (
            f"[{row['id']}] Forbidden {forbidden_ids & retrieved_ids} leaked for query: {row['query']}"
        )
