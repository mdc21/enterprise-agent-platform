"""Tests for enterprise corpus parsing and section-aware Markdown chunking."""

from __future__ import annotations

from agents.rag_km_agent.config import DEFAULT_CORPUS_DIR
from agents.rag_km_agent.ingest import chunk_corpus, load_corpus_documents


def test_load_synthetic_corpus_documents():
    docs = load_corpus_documents(DEFAULT_CORPUS_DIR)
    assert len(docs) == 21

    by_id = {d.metadata.doc_id: d for d in docs}
    # Verify versioned active vs deprecated pairs exist for recency evaluation
    assert by_id["HR-REMOTE-2024-v1"].metadata.status == "deprecated"
    assert by_id["HR-REMOTE-2026-v3"].metadata.status == "active"
    assert by_id["HR-REMOTE-2026-v3"].metadata.supersedes == "HR-REMOTE-2024-v1"

    assert by_id["FIN-TRAVEL-2024-v2"].metadata.status == "deprecated"
    assert by_id["FIN-TRAVEL-2026-v3"].metadata.status == "active"

    assert by_id["SEC-AI-2025-v1"].metadata.status == "deprecated"
    assert by_id["SEC-AI-2026-v2"].metadata.status == "active"

    # Verify RBAC restricted documents exist
    assert by_id["LEG-MA-2026-v1"].metadata.access_level == "restricted"
    assert by_id["HR-EXEC-2026-v1"].metadata.access_level == "restricted"


def test_section_aware_chunking_preserves_metadata_and_headers():
    docs = load_corpus_documents(DEFAULT_CORPUS_DIR)
    chunks = chunk_corpus(docs, chunk_size_chars=900, chunk_overlap_chars=150)

    assert len(chunks) >= len(docs) * 2
    chunk_ids = [c.chunk_id for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids)), "Chunk IDs must be globally unique"

    for chunk in chunks:
        assert chunk.doc_id == chunk.metadata.doc_id
        assert chunk.doc_id in chunk.text
        assert chunk.section_heading
        assert chunk.metadata.effective_date
