"""Typed RAG domain configuration and canonical AgentBundle loader for rag_km_agent."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from eval_framework.auth import validate_version_id
from eval_framework.schemas import AgentBundle
from eval_framework.version_registry import VersionRegistry

AGENT_ROOT = Path(__file__).resolve().parent
DEFAULT_CORPUS_DIR = AGENT_ROOT / "corpus"
DEFAULT_VERSIONS_DIR = AGENT_ROOT / "versions"
DEFAULT_CANDIDATES_DIR = AGENT_ROOT / "candidates"
DEFAULT_DATASETS_DIR = AGENT_ROOT / "datasets"
DEFAULT_PERSIST_DIR = AGENT_ROOT / ".chroma_db"

AccessLevel = Literal["public", "internal", "restricted"]
RerankerMode = Literal["lexical_overlap", "gemini"]

ACCESS_LEVEL_HIERARCHY: dict[str, set[str]] = {
    "public": {"public"},
    "internal": {"public", "internal"},
    "restricted": {"public", "internal", "restricted"},
}


class RetrievalConfig(BaseModel):
    """Tunable RAG retrieval parameters stored in domain_config.yaml."""

    top_k: int = Field(default=5, ge=1, le=50)
    dense_top_k: int = Field(default=12, ge=1, le=100)
    bm25_top_k: int = Field(default=12, ge=1, le=100)
    dense_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    bm25_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1)
    include_deprecated: bool = Field(
        default=False,
        description="Whether deprecated/superseded documents may be returned.",
    )
    max_access_level: AccessLevel = Field(
        default="internal",
        description="Maximum RBAC access level visible to the caller.",
    )
    recency_boost_weight: float = Field(
        default=0.15,
        ge=0.0,
        le=2.0,
        description="Weight of exponential recency bonus applied to fused scores.",
    )
    recency_half_life_days: int = Field(default=365, ge=1)
    enable_reranker: bool = Field(default=True)
    reranker_mode: RerankerMode = Field(default="lexical_overlap")
    reranker_model: str | None = Field(
        default=None,
        description="Optional Gemini model override for reranking; defaults to manifest generator.",
    )
    min_score_threshold: float = Field(default=0.0, ge=0.0)
    chunk_size_chars: int = Field(default=900, ge=200, le=4000)
    chunk_overlap_chars: int = Field(default=150, ge=0, le=1000)


class EmbeddingDomainConfig(BaseModel):
    """Embedding settings stored in domain_config.yaml."""

    model: str = Field(default="gemini-embedding-001")
    dimensions: int = Field(default=768, ge=64, le=3072)


class RAGGenerationBehavior(BaseModel):
    """RAG-specific generation guardrails stored in domain_config.yaml."""

    require_citations: bool = True
    abstain_when_insufficient: bool = True


class RAGDomainConfig(BaseModel):
    """Strongly typed view of AgentBundle.domain_config for rag_km_agent."""

    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    embedding: EmbeddingDomainConfig = Field(default_factory=EmbeddingDomainConfig)
    generation: RAGGenerationBehavior = Field(default_factory=RAGGenerationBehavior)


def parse_rag_domain_config(bundle: AgentBundle) -> RAGDomainConfig:
    """Validate and parse the opaque AgentBundle.domain_config dict into RAGDomainConfig."""
    return RAGDomainConfig.model_validate(bundle.domain_config or {})


def load_agent_bundle(
    version: str = "active",
    versions_dir: Path | None = None,
) -> AgentBundle:
    """Load an immutable canonical AgentBundle (resolves `active.yaml` when version='active')."""
    base_dir = (versions_dir or DEFAULT_VERSIONS_DIR).resolve()
    if version.strip().lower() == "active":
        registry = VersionRegistry(base_dir.parent)
        validated_version = registry.resolve_active_version()
    else:
        validated_version = validate_version_id(version)
    bundle_dir = (base_dir / validated_version).resolve()
    if bundle_dir.parent != base_dir:
        raise ValueError(f"Version path traversal blocked: '{version}'")
    return AgentBundle.from_dir(bundle_dir)
