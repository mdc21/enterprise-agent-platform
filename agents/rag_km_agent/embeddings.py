"""Embedding providers: Gemini API (google-genai) + deterministic local hash fallback."""

from __future__ import annotations

import hashlib
import math
import os
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Normalize a vector to unit L2 norm for cosine similarity."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return [0.0 for _ in vector]
    return [float(v / norm) for v in vector]


class EmbeddingProvider(ABC):
    """Abstract interface for dense text embedding backends."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensionality of output embeddings."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable identifier of the provider/model."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of corpus document chunks."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Dense embeddings powered by Google's google-genai SDK (gemini-embedding-001)."""

    def __init__(
        self,
        model: str = "gemini-embedding-001",
        output_dimensionality: int = 768,
        api_key: str | None = None,
        batch_size: int = 50,
    ) -> None:
        from google import genai

        resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not resolved_key:
            raise ValueError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is required for GeminiEmbeddingProvider. "
                "Set it in .env or use RAG_EMBEDDING_BACKEND=local_hash for offline testing."
            )
        self._client = genai.Client(api_key=resolved_key)
        self._model = model
        self._dim = output_dimensionality
        self._batch_size = batch_size

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def provider_name(self) -> str:
        return f"gemini:{self._model}@{self._dim}"

    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        from google.genai import types

        vectors: list[list[float]] = []
        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self._dim,
        )
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            result = self._client.models.embed_content(
                model=self._model,
                contents=batch,
                config=config,
            )
            if not result.embeddings:
                raise RuntimeError("Gemini embed_content returned no embeddings.")
            for emb in result.embeddings:
                vectors.append(l2_normalize(emb.values))
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed_batch(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text], task_type="RETRIEVAL_QUERY")[0]


class LocalHashEmbeddingProvider(EmbeddingProvider):
    """Deterministic feature-hashing dense embedder for offline testing & CI.

    Uses signed hashing over word unigrams, word bigrams, and character trigrams,
    producing L2-normalized dense vectors compatible with ChromaDB cosine indexing.
    """

    def __init__(self, dimension: int = 384) -> None:
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def provider_name(self) -> str:
        return f"local_hash@{self._dim}"

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = TOKEN_RE.findall(text.lower())
        features: list[tuple[str, float]] = []

        for tok in tokens:
            features.append((f"w:{tok}", 2.0))
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append((f"c:{tok[i:i+3]}", 0.5))

        for i in range(len(tokens) - 1):
            features.append((f"b:{tokens[i]}_{tokens[i+1]}", 1.5))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self._dim
            sign = 1.0 if (val & 1) == 0 else -1.0
            vec[idx] += sign * weight

        return l2_normalize(vec)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


def build_embedding_provider(
    backend: str | None = None,
    model: str = "gemini-embedding-001",
    output_dimensionality: int = 768,
    api_key: str | None = None,
) -> EmbeddingProvider:
    """Factory that builds either GeminiEmbeddingProvider or LocalHashEmbeddingProvider."""
    resolved_backend = (backend or os.getenv("RAG_EMBEDDING_BACKEND") or "gemini").strip().lower()
    if resolved_backend == "local_hash":
        return LocalHashEmbeddingProvider(dimension=min(output_dimensionality, 384))
    if resolved_backend == "gemini":
        return GeminiEmbeddingProvider(
            model=model,
            output_dimensionality=output_dimensionality,
            api_key=api_key,
        )
    raise ValueError(f"Unsupported embedding backend: {resolved_backend!r}. Use 'gemini' or 'local_hash'.")
