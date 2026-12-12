"""Core domain schemas for documents, retrieval traces, citations, and RAG responses."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from agents.rag_km_agent.config import AccessLevel, RetrievalConfig

DocumentStatus = Literal["active", "deprecated", "draft"]


class DocumentMetadata(BaseModel):
    """Structured enterprise metadata parsed from corpus frontmatter."""

    doc_id: str
    title: str
    department: str
    version: str
    effective_date: str  # ISO YYYY-MM-DD
    last_updated: str  # ISO YYYY-MM-DD
    status: DocumentStatus = "active"
    access_level: AccessLevel = "internal"
    owner: str = "Unknown"
    tags: list[str] = Field(default_factory=list)
    supersedes: str | None = None
    superseded_by: str | None = None
    source_path: str = ""


class EnterpriseDocument(BaseModel):
    """Full parsed enterprise document before chunking."""

    metadata: DocumentMetadata
    content: str


class DocumentChunk(BaseModel):
    """Indexable chunk carrying full provenance and enterprise metadata."""

    chunk_id: str
    doc_id: str
    section_heading: str
    text: str
    chunk_index: int
    metadata: DocumentMetadata


class RetrievalFilter(BaseModel):
    """Per-query metadata filter overrides."""

    departments: list[str] | None = None
    statuses: list[DocumentStatus] | None = None
    include_deprecated: bool | None = None
    max_access_level: AccessLevel | None = None
    effective_after: str | None = None  # ISO YYYY-MM-DD inclusive
    tags: list[str] | None = None


class RetrievedChunk(BaseModel):
    """Single retrieved chunk with full hybrid scoring breakdown."""

    chunk: DocumentChunk
    score: float
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float = 0.0
    recency_boost: float = 0.0
    rerank_score: float | None = None
    rank: int


class Citation(BaseModel):
    """Structured citation linking a generated claim to a retrieved chunk."""

    doc_id: str
    title: str
    version: str
    section_heading: str
    chunk_id: str
    effective_date: str
    status: DocumentStatus


class RAGTrace(BaseModel):
    """Complete execution trace designed for downstream eval_framework consumption."""

    trace_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    agent_version: str
    query: str
    retrieval_config: RetrievalConfig
    applied_filters: dict[str, Any] = Field(default_factory=dict)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    prompt_context_chars: int = 0
    model: str
    latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    token_usage: dict[str, int] = Field(default_factory=dict)


class RAGResponse(BaseModel):
    """Final structured response from RAGGeneratorAgent."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    cited_doc_ids: list[str] = Field(default_factory=list)
    abstained: bool = False
    trace: RAGTrace
