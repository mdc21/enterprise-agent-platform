"""Local hybrid RAG environment: ChromaDB dense vectors + BM25 lexical + RRF + recency + reranking.

Designed cleanly so Phase 2's eval_framework `EnvironmentAdapter` can wrap or subclass it
without leaking RAG-specific internals into the core evaluation framework.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any
from uuid import uuid4

import chromadb
from chromadb.errors import NotFoundError
from rank_bm25 import BM25Okapi

_CHROMA_EPHEMERAL_LOCK = threading.Lock()

from agents.rag_km_agent.config import (
    ACCESS_LEVEL_HIERARCHY,
    DEFAULT_CORPUS_DIR,
    DEFAULT_PERSIST_DIR,
    RetrievalConfig,
)
from agents.rag_km_agent.embeddings import (
    EmbeddingProvider,
    LocalHashEmbeddingProvider,
    build_embedding_provider,
)
from agents.rag_km_agent.ingest import chunk_corpus, load_corpus_documents
from agents.rag_km_agent.models import (
    DocumentChunk,
    DocumentMetadata,
    RetrievalFilter,
    RetrievedChunk,
)
from eval_framework.adapters.base import EnvironmentAdapter

logger = logging.getLogger(__name__)

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "my",
        "of",
        "on",
        "or",
        "our",
        "should",
        "that",
        "the",
        "their",
        "there",
        "this",
        "to",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
        "you",
        "your",
    }
)
BM25_TOKEN_RE = re.compile(r"[a-z0-9$%]+(?:[-_.][a-z0-9]+)*")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text while preserving enterprise identifiers (SEV-1, $750, Tier-0, v3.0)."""
    tokens = BM25_TOKEN_RE.findall(text.lower())
    filtered = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return filtered or tokens


def _date_to_int(iso_date: str) -> int:
    """Convert YYYY-MM-DD to integer YYYYMMDD for ChromaDB numeric range filtering."""
    try:
        dt = date.fromisoformat(iso_date[:10])
        return dt.year * 10000 + dt.month * 100 + dt.day
    except ValueError:
        return 19700101


def _parse_iso_date(iso_date: str) -> date:
    try:
        return date.fromisoformat(iso_date[:10])
    except ValueError:
        return date(1970, 1, 1)


def _chunk_to_chroma_metadata(chunk: DocumentChunk) -> dict[str, Any]:
    meta = chunk.metadata
    tags_joined = "|" + "|".join(t.lower() for t in meta.tags) + "|" if meta.tags else "|"
    return {
        "doc_id": meta.doc_id,
        "title": meta.title,
        "department": meta.department.lower(),
        "version": meta.version,
        "effective_date": meta.effective_date,
        "effective_date_int": _date_to_int(meta.effective_date),
        "last_updated": meta.last_updated,
        "status": meta.status,
        "access_level": meta.access_level,
        "owner": meta.owner,
        "tags_pipe": tags_joined,
        "section_heading": chunk.section_heading,
        "chunk_index": chunk.chunk_index,
        "metadata_json": meta.model_dump_json(),
    }


def _chroma_record_to_chunk(chunk_id: str, text: str, raw_meta: dict[str, Any]) -> DocumentChunk:
    meta = DocumentMetadata.model_validate_json(raw_meta["metadata_json"])
    return DocumentChunk(
        chunk_id=chunk_id,
        doc_id=raw_meta["doc_id"],
        section_heading=raw_meta.get("section_heading", ""),
        text=text,
        chunk_index=int(raw_meta.get("chunk_index", 0)),
        metadata=meta,
    )


class LocalRAGEnvironment:
    """Hybrid ChromaDB + BM25 enterprise retrieval environment."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider | None = None,
        persist_dir: Path | str | None = None,
        collection_name: str = "enterprise_km_v1",
        in_memory: bool = False,
        reference_date: date | None = None,
        reranker_gemini_client: Any | None = None,
    ) -> None:
        self.embedding_provider = embedding_provider or build_embedding_provider()
        self.collection_name = collection_name
        self.in_memory = in_memory
        self.persist_dir = Path(persist_dir) if persist_dir is not None else DEFAULT_PERSIST_DIR
        self.reference_date = reference_date or date.today()
        self._reranker_gemini_client = reranker_gemini_client

        if in_memory:
            self._chroma_client = chromadb.EphemeralClient()
        else:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._chroma_client = chromadb.PersistentClient(path=str(self.persist_dir))

        self._collection = self._get_or_create_collection()

        # In-memory chunk cache and BM25 structures (hydrated lazily from ChromaDB if persisted)
        self._chunks: list[DocumentChunk] = []
        self._chunks_by_id: dict[str, DocumentChunk] = {}
        self._bm25_corpus_tokens: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        self._hydrate_from_chroma_if_needed()

    def _get_or_create_collection(self):
        return self._chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _rebuild_bm25(self, chunks: list[DocumentChunk]) -> None:
        self._chunks = list(chunks)
        self._chunks_by_id = {c.chunk_id: c for c in self._chunks}
        self._bm25_corpus_tokens = [
            tokenize_for_bm25(
                f"{c.metadata.title} {c.section_heading} {' '.join(c.metadata.tags)} {c.text}"
            )
            for c in self._chunks
        ]
        self._bm25 = BM25Okapi(self._bm25_corpus_tokens) if self._bm25_corpus_tokens else None

    def _hydrate_from_chroma_if_needed(self) -> None:
        """Load persisted chunks from ChromaDB so BM25 hybrid search works across restarts."""
        if self._chunks:
            return
        count = self._collection.count()
        if count == 0:
            return
        records = self._collection.get(include=["documents", "metadatas"])
        ids = records.get("ids") or []
        docs = records.get("documents") or []
        metas = records.get("metadatas") or []
        chunks = [
            _chroma_record_to_chunk(cid, text, meta)
            for cid, text, meta in zip(ids, docs, metas)
        ]
        chunks.sort(key=lambda c: (c.doc_id, c.chunk_index))
        self._rebuild_bm25(chunks)

    def reset(self) -> None:
        """Clear both ChromaDB collection and in-memory BM25 index."""
        try:
            self._chroma_client.delete_collection(name=self.collection_name)
        except (NotFoundError, ValueError):
            logger.debug("Collection %s did not exist during reset.", self.collection_name)
        self._collection = self._get_or_create_collection()
        self._rebuild_bm25([])

    def ingest_chunks(self, chunks: list[DocumentChunk], reset: bool = True) -> int:
        """Embed and index DocumentChunks into ChromaDB and BM25."""
        if reset:
            self.reset()

        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        embeddings = self.embedding_provider.embed_documents(texts)
        ids = [c.chunk_id for c in chunks]
        metadatas = [_chunk_to_chroma_metadata(c) for c in chunks]

        self._collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        # Merge with existing chunks if not resetting
        if reset:
            self._rebuild_bm25(chunks)
        else:
            merged = dict(self._chunks_by_id)
            for c in chunks:
                merged[c.chunk_id] = c
            sorted_chunks = sorted(merged.values(), key=lambda c: (c.doc_id, c.chunk_index))
            self._rebuild_bm25(sorted_chunks)

        return len(chunks)

    def ingest_corpus(
        self,
        corpus_dir: Path | None = None,
        config: RetrievalConfig | None = None,
        reset: bool = True,
    ) -> dict[str, int]:
        """Load Markdown corpus, chunk it, and populate ChromaDB + BM25 indexes."""
        cfg = config or RetrievalConfig()
        docs = load_corpus_documents(corpus_dir or DEFAULT_CORPUS_DIR)
        chunks = chunk_corpus(
            docs,
            chunk_size_chars=cfg.chunk_size_chars,
            chunk_overlap_chars=cfg.chunk_overlap_chars,
        )
        indexed = self.ingest_chunks(chunks, reset=reset)
        return {"documents": len(docs), "chunks": indexed}

    def _resolve_effective_filters(
        self,
        config: RetrievalConfig,
        filters: RetrievalFilter | None,
    ) -> dict[str, Any]:
        include_deprecated = (
            filters.include_deprecated
            if filters and filters.include_deprecated is not None
            else config.include_deprecated
        )
        max_access = (
            filters.max_access_level
            if filters and filters.max_access_level is not None
            else config.max_access_level
        )
        allowed_access = sorted(ACCESS_LEVEL_HIERARCHY[max_access])

        if filters and filters.statuses:
            allowed_statuses = list(filters.statuses)
        elif include_deprecated:
            allowed_statuses = ["active", "deprecated"]
        else:
            allowed_statuses = ["active"]

        return {
            "departments": [d.lower() for d in filters.departments]
            if filters and filters.departments
            else None,
            "statuses": allowed_statuses,
            "allowed_access_levels": allowed_access,
            "max_access_level": max_access,
            "include_deprecated": include_deprecated,
            "effective_after": filters.effective_after if filters else None,
            "tags": [t.lower() for t in filters.tags] if filters and filters.tags else None,
        }

    def _matches_chunk(self, chunk: DocumentChunk, eff: dict[str, Any]) -> bool:
        meta = chunk.metadata
        if meta.access_level not in eff["allowed_access_levels"]:
            return False
        if meta.status not in eff["statuses"]:
            return False
        if eff["departments"] and meta.department.lower() not in eff["departments"]:
            return False
        if eff["effective_after"] and (
            _date_to_int(meta.effective_date) < _date_to_int(eff["effective_after"])
        ):
            return False
        if eff["tags"]:
            chunk_tags = {t.lower() for t in meta.tags}
            if not any(t in chunk_tags for t in eff["tags"]):
                return False
        return True

    def _build_chroma_where(self, eff: dict[str, Any]) -> dict[str, Any] | None:
        clauses: list[dict[str, Any]] = []
        clauses.append({"access_level": {"$in": eff["allowed_access_levels"]}})
        clauses.append({"status": {"$in": eff["statuses"]}})
        if eff["departments"]:
            clauses.append({"department": {"$in": eff["departments"]}})
        if eff["effective_after"]:
            clauses.append({"effective_date_int": {"$gte": _date_to_int(eff["effective_after"])}})
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    def _dense_search(
        self,
        query: str,
        eff: dict[str, Any],
        limit: int,
    ) -> list[tuple[str, float]]:
        """Query ChromaDB with cosine similarity and metadata filtering."""
        eligible_count = sum(1 for c in self._chunks if self._matches_chunk(c, eff))
        if eligible_count == 0:
            return []

        query_embedding = self.embedding_provider.embed_query(query)
        n_results = min(limit, eligible_count)
        where = self._build_chroma_where(eff)

        res = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where,
            include=["distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        distances = (res.get("distances") or [[]])[0]

        results: list[tuple[str, float]] = []
        for cid, dist in zip(ids, distances):
            chunk = self._chunks_by_id.get(cid)
            if chunk is None or not self._matches_chunk(chunk, eff):
                continue
            # Chroma cosine distance = 1 - cosine_similarity; convert to similarity in [0, 1]
            sim = max(0.0, 1.0 - float(dist))
            results.append((cid, sim))
        return results

    def _bm25_search(
        self,
        query: str,
        eff: dict[str, Any],
        limit: int,
    ) -> list[tuple[str, float]]:
        """Run BM25 lexical search over metadata-eligible chunks."""
        if not self._bm25 or not self._chunks:
            return []

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        scored: list[tuple[str, float]] = []
        for chunk, score in zip(self._chunks, scores):
            if score <= 0.0:
                continue
            if not self._matches_chunk(chunk, eff):
                continue
            scored.append((chunk.chunk_id, float(score)))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]

    def _compute_recency_boost(self, chunk: DocumentChunk, config: RetrievalConfig) -> float:
        """Exponential decay bonus rewarding fresher effective_date policies."""
        if config.recency_boost_weight <= 0.0:
            return 0.0
        eff_date = _parse_iso_date(chunk.metadata.effective_date)
        age_days = max(0, (self.reference_date - eff_date).days)
        decay = math.exp(-math.log(2.0) * age_days / float(config.recency_half_life_days))
        # Scale down recency boost to RRF score order of magnitude (~0.015)
        scale = 1.0 / float(config.rrf_k + 1)
        boost = config.recency_boost_weight * decay * scale
        if chunk.metadata.status == "deprecated":
            boost -= 0.5 * config.recency_boost_weight * scale
        return boost

    def _rerank_lexical_overlap(
        self,
        query: str,
        candidates: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """Fast deterministic reranker scoring query token coverage & title/section alignment."""
        q_tokens = set(tokenize_for_bm25(query))
        if not q_tokens:
            return candidates

        reranked: list[RetrievedChunk] = []
        for item in candidates:
            chunk = item.chunk
            body_tokens = set(tokenize_for_bm25(chunk.text))
            title_tokens = set(
                tokenize_for_bm25(
                    f"{chunk.metadata.title} {chunk.section_heading} {' '.join(chunk.metadata.tags)}"
                )
            )
            coverage = len(q_tokens & body_tokens) / float(len(q_tokens))
            title_cov = len(q_tokens & title_tokens) / float(len(q_tokens))
            rerank_signal = 0.65 * coverage + 0.35 * title_cov

            # Blend normalized RRF + recency with lexical rerank signal
            combined = item.score + (0.012 * rerank_signal)
            reranked.append(
                item.model_copy(
                    update={
                        "rerank_score": round(rerank_signal, 4),
                        "score": combined,
                    }
                )
            )

        reranked.sort(key=lambda r: r.score, reverse=True)
        return reranked

    def _rerank_gemini(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        model: str,
    ) -> list[RetrievedChunk]:
        """LLM-based relevance reranker via google-genai JSON scoring (falls back cleanly)."""
        try:
            from google import genai
            from google.genai import types

            client = self._reranker_gemini_client
            if client is None:
                api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
                if not api_key:
                    return self._rerank_lexical_overlap(query, candidates)
                client = genai.Client(api_key=api_key)

            passages_block = "\n\n".join(
                f"[{idx}] ({c.chunk.doc_id} v{c.chunk.metadata.version}, "
                f"effective {c.chunk.metadata.effective_date}, status={c.chunk.metadata.status})\n"
                f"{c.chunk.text[:600]}"
                for idx, c in enumerate(candidates)
            )
            prompt = (
                "Score each passage from 0.0 to 1.0 for how directly and accurately it answers "
                "the user query. Prefer active, current policies over deprecated ones.\n"
                'Return strictly JSON: {"scores": [{"index": 0, "score": 0.95}, ...]}.\n\n'
                f"Query: {query}\n\nPassages:\n{passages_block}"
            )
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            parsed = json.loads(resp.text or "{}")
            score_map = {
                int(entry["index"]): max(0.0, min(1.0, float(entry["score"])))
                for entry in parsed.get("scores", [])
                if "index" in entry and "score" in entry
            }
            if not score_map:
                return self._rerank_lexical_overlap(query, candidates)

            reranked: list[RetrievedChunk] = []
            for idx, item in enumerate(candidates):
                llm_score = score_map.get(idx, 0.0)
                combined = 0.7 * llm_score + 0.3 * min(1.0, item.score * 40.0)
                reranked.append(
                    item.model_copy(
                        update={
                            "rerank_score": round(llm_score, 4),
                            "score": combined,
                        }
                    )
                )
            reranked.sort(key=lambda r: r.score, reverse=True)
            return reranked
        except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
            logger.warning("Gemini reranker failed (%s); falling back to lexical reranker.", exc)
            return self._rerank_lexical_overlap(query, candidates)

    def retrieve(
        self,
        query: str,
        config: RetrievalConfig | None = None,
        filters: RetrievalFilter | None = None,
        reranker_model: str | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        """Execute hybrid Dense + BM25 search with RRF fusion, recency boost, and reranking.

        Returns:
            (retrieved_chunks, applied_filters_dict)
        """
        self._hydrate_from_chroma_if_needed()
        cfg = config or RetrievalConfig()
        eff = self._resolve_effective_filters(cfg, filters)

        if not self._chunks:
            return [], eff

        dense_hits = self._dense_search(query, eff, limit=cfg.dense_top_k)
        bm25_hits = self._bm25_search(query, eff, limit=cfg.bm25_top_k)

        dense_rank_map = {cid: rank for rank, (cid, _) in enumerate(dense_hits, start=1)}
        dense_score_map = {cid: score for cid, score in dense_hits}
        bm25_rank_map = {cid: rank for rank, (cid, _) in enumerate(bm25_hits, start=1)}
        bm25_score_map = {cid: score for cid, score in bm25_hits}

        candidate_ids = set(dense_rank_map.keys()) | set(bm25_rank_map.keys())
        fused: list[RetrievedChunk] = []

        for cid in candidate_ids:
            chunk = self._chunks_by_id[cid]
            rrf = 0.0
            if cid in dense_rank_map:
                rrf += cfg.dense_weight / float(cfg.rrf_k + dense_rank_map[cid])
            if cid in bm25_rank_map:
                rrf += cfg.bm25_weight / float(cfg.rrf_k + bm25_rank_map[cid])

            recency_boost = self._compute_recency_boost(chunk, cfg)
            total_score = rrf + recency_boost

            fused.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=total_score,
                    dense_score=round(dense_score_map[cid], 4) if cid in dense_score_map else None,
                    bm25_score=round(bm25_score_map[cid], 4) if cid in bm25_score_map else None,
                    rrf_score=round(rrf, 6),
                    recency_boost=round(recency_boost, 6),
                    rerank_score=None,
                    rank=0,
                )
            )

        fused.sort(key=lambda r: r.score, reverse=True)

        if cfg.enable_reranker and fused:
            if cfg.reranker_mode == "gemini":
                resolved_rerank_model = cfg.reranker_model or reranker_model
                if resolved_rerank_model:
                    fused = self._rerank_gemini(
                        query,
                        fused[: max(cfg.top_k * 2, 10)],
                        model=resolved_rerank_model,
                    )
                else:
                    logger.warning(
                        "Gemini reranker requested without a model; falling back to lexical."
                    )
                    fused = self._rerank_lexical_overlap(query, fused)
            else:
                fused = self._rerank_lexical_overlap(query, fused)

        filtered = [r for r in fused if r.score >= cfg.min_score_threshold][: cfg.top_k]
        ranked = [
            item.model_copy(update={"rank": idx, "score": round(item.score, 6)})
            for idx, item in enumerate(filtered, start=1)
        ]
        return ranked, eff

    def list_documents(self) -> list[DocumentMetadata]:
        """Return unique document metadata records currently indexed."""
        self._hydrate_from_chroma_if_needed()
        by_doc: dict[str, DocumentMetadata] = {}
        for chunk in self._chunks:
            by_doc.setdefault(chunk.doc_id, chunk.metadata)
        return sorted(by_doc.values(), key=lambda m: (m.department, m.doc_id))

    def get_document_chunks(self, doc_id: str) -> list[DocumentChunk]:
        """Return all indexed chunks belonging to a specific doc_id."""
        self._hydrate_from_chroma_if_needed()
        return [c for c in self._chunks if c.doc_id == doc_id]

    def stats(self) -> dict[str, Any]:
        """Return index statistics for diagnostics & monitoring."""
        self._hydrate_from_chroma_if_needed()
        docs = self.list_documents()
        active_docs = sum(1 for d in docs if d.status == "active")
        deprecated_docs = sum(1 for d in docs if d.status == "deprecated")
        return {
            "collection_name": self.collection_name,
            "embedding_provider": self.embedding_provider.provider_name,
            "total_documents": len(docs),
            "active_documents": active_docs,
            "deprecated_documents": deprecated_docs,
            "total_chunks": len(self._chunks),
            "persist_dir": ":memory:" if self.in_memory else str(self.persist_dir),
        }


class RAGSnapshotAdapter(EnvironmentAdapter):
    """Pluggable Snapshot Adapter (Functional Spec Sec 4.A / Tech Spec Sec 3.C).

    Isolates offline benchmark trials against a frozen corpus/index snapshot so
    prompt or config improvements are measured without live knowledge-base drift.
    """

    def __init__(
        self,
        *,
        corpus_dir: Path | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        reference_date: date | None = None,
        retrieval_config: RetrievalConfig | None = None,
    ) -> None:
        self.corpus_dir = corpus_dir or DEFAULT_CORPUS_DIR
        self.embedding_provider = embedding_provider or LocalHashEmbeddingProvider(dimension=256)
        self.reference_date = reference_date or date(2026, 12, 12)
        self.retrieval_config = retrieval_config or RetrievalConfig()
        self._env: LocalRAGEnvironment | None = None
        self._snapshot_hash: str = ""
        self._call_history: list[dict[str, Any]] = []
        self._task_seed: dict[str, Any] = {}

    def setup(self, task_seed: dict[str, Any]) -> None:
        """Build or reset a frozen in-memory RAG snapshot for the offline trial."""
        self._task_seed = dict(task_seed)
        self._call_history = []

        seed_corpus = Path(task_seed["corpus_dir"]) if "corpus_dir" in task_seed else self.corpus_dir
        seed_ref_date = (
            date.fromisoformat(task_seed["reference_date"])
            if "reference_date" in task_seed
            else self.reference_date
        )
        collection = (
            f"snapshot_{task_seed.get('task_id', 'eval')}_"
            f"{task_seed.get('trial_index', 0)}_{uuid4().hex[:8]}"
        )

        with _CHROMA_EPHEMERAL_LOCK:
            self._env = LocalRAGEnvironment(
                embedding_provider=self.embedding_provider,
                collection_name=collection,
                in_memory=True,
                reference_date=seed_ref_date,
            )
            self._env.ingest_corpus(
                corpus_dir=seed_corpus,
                config=self.retrieval_config,
                reset=True,
            )

        # Deterministic fingerprint of frozen snapshot chunks for audit traceability
        hasher = hashlib.sha256()
        for doc in self._env.list_documents():
            hasher.update(f"{doc.doc_id}:{doc.version}:{doc.status}:{doc.effective_date}\n".encode())
        self._snapshot_hash = hasher.hexdigest()[:16]

    @property
    def rag_env(self) -> LocalRAGEnvironment:
        if self._env is None:
            raise RuntimeError("RAGSnapshotAdapter.setup(task_seed) must be called before use.")
        return self._env

    def get_tools(self) -> dict[str, Callable[..., Any]]:
        """Expose the frozen search_knowledge_base tool bound to this snapshot."""
        env = self.rag_env

        def search_knowledge_base(
            query: str,
            *,
            config: RetrievalConfig | None = None,
            filters: RetrievalFilter | None = None,
            reranker_model: str | None = None,
        ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
            with _CHROMA_EPHEMERAL_LOCK:
                hits, applied = env.retrieve(
                    query=query,
                    config=config or self.retrieval_config,
                    filters=filters,
                    reranker_model=reranker_model,
                )
            self._call_history.append(
                {
                    "tool": "search_knowledge_base",
                    "query": query,
                    "applied_filters": applied,
                    "retrieved_doc_ids": [h.chunk.doc_id for h in hits],
                    "num_chunks": len(hits),
                }
            )
            return hits, applied

        return {"search_knowledge_base": search_knowledge_base}

    def capture_state(self) -> dict[str, Any]:
        """Export frozen snapshot state & retrieval call history (side-effect-free)."""
        if self._env is None:
            return {"snapshot_initialized": False}
        stats = self._env.stats()
        return {
            "adapter_type": "rag_snapshot",
            "snapshot_hash": self._snapshot_hash,
            "task_seed": self._task_seed,
            "index_stats": stats,
            "retrieval_calls": list(self._call_history),
        }

    def teardown(self) -> None:
        if self._env is not None:
            with _CHROMA_EPHEMERAL_LOCK:
                self._env.reset()
                self._env = None
