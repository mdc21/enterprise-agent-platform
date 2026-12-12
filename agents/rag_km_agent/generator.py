"""Enterprise RAG Generator Agent integrated with eval_framework (Reference Impl #1)."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from agents.rag_km_agent.config import (
    ACCESS_LEVEL_HIERARCHY,
    RAGDomainConfig,
    RetrievalConfig,
    load_agent_bundle,
    parse_rag_domain_config,
)
from agents.rag_km_agent.local_rag import LocalRAGEnvironment
from agents.rag_km_agent.models import (
    Citation,
    RAGResponse,
    RAGTrace,
    RetrievalFilter,
    RetrievedChunk,
)
from eval_framework.llm_gateway import LLMGateway, parse_model_spec
from eval_framework.schemas import (
    AgentBundle,
    EnvironmentMode,
    ExecutionBundle,
    ToolCallRecord,
    TrajectoryStep,
    UserContext,
)

CITATION_RE = re.compile(r"\[([A-Z]{2,6}-[A-Z0-9-]+-v[0-9]+(?:\.[0-9]+)?)\]")

ABSTENTION_PREFIX = "I cannot answer this based on the available enterprise knowledge base documents."
ABSTENTION_PHRASES = (
    "i cannot answer this based on the available enterprise knowledge base",
    "not contain enough information",
    "no relevant information in the provided",
    "not mentioned in the provided",
    "insufficient context",
)


class LLMGenerationResult:
    """Normalized LLM output returned by injectable test backends or LLMGateway."""

    def __init__(
        self,
        text: str,
        token_usage: dict[str, int] | None = None,
        cost_usd: float = 0.0,
    ) -> None:
        self.text = text
        self.token_usage = token_usage or {}
        self.cost_usd = cost_usd


class LLMBackend(Protocol):
    """Minimal protocol enabling clean dependency injection for deterministic unit tests."""

    def generate(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_output_tokens: int,
    ) -> LLMGenerationResult: ...


def format_retrieved_context(retrieved: list[RetrievedChunk]) -> str:
    """Render retrieved chunks into a clearly structured, citation-ready context block."""
    blocks: list[str] = []
    for item in retrieved:
        meta = item.chunk.metadata
        header = (
            f"### Source {item.rank}: [{meta.doc_id}] {meta.title}\n"
            f"- Version: {meta.version} | Effective Date: {meta.effective_date} "
            f"| Status: {meta.status} | Department: {meta.department} "
            f"| Access: {meta.access_level} | Section: {item.chunk.section_heading}\n"
        )
        blocks.append(f"{header}\n{item.chunk.text}")
    return "\n\n---\n\n".join(blocks)


def format_few_shots(bundle: AgentBundle) -> str:
    """Render bundle few-shot examples when present in prompts/few_shots.json."""
    if not bundle.few_shots:
        return ""
    lines = ["## Reference Examples"]
    for idx, fs in enumerate(bundle.few_shots, start=1):
        traj = (
            json.dumps(fs.ideal_trajectory, indent=2)
            if isinstance(fs.ideal_trajectory, dict)
            else str(fs.ideal_trajectory)
        )
        lines.append(f"Example {idx}:\n- Question: {fs.input}\n- Ideal Handling:\n{traj}")
    return "\n\n".join(lines)


def extract_citations(
    answer_text: str,
    retrieved: list[RetrievedChunk],
) -> tuple[list[Citation], list[str]]:
    """Extract cited doc IDs from the answer and resolve them to retrieved chunks."""
    mentioned_ids: list[str] = []
    seen: set[str] = set()
    for doc_id in CITATION_RE.findall(answer_text):
        if doc_id not in seen:
            seen.add(doc_id)
            mentioned_ids.append(doc_id)

    by_doc: dict[str, RetrievedChunk] = {}
    for item in retrieved:
        by_doc.setdefault(item.chunk.doc_id, item)

    citations: list[Citation] = []
    for doc_id in mentioned_ids:
        matched = by_doc.get(doc_id)
        if matched is None:
            continue
        meta = matched.chunk.metadata
        citations.append(
            Citation(
                doc_id=meta.doc_id,
                title=meta.title,
                version=meta.version,
                section_heading=matched.chunk.section_heading,
                chunk_id=matched.chunk.chunk_id,
                effective_date=meta.effective_date,
                status=meta.status,
            )
        )
    return citations, mentioned_ids


def detect_abstention(answer_text: str) -> bool:
    """Detect whether the generator abstained due to insufficient knowledge base evidence."""
    lowered = answer_text.strip().lower()
    return any(phrase in lowered for phrase in ABSTENTION_PHRASES)


def resolve_max_access_from_roles(roles: list[str]) -> str:
    """Map RBAC user roles to the highest allowed RAG access_level."""
    lowered = {r.lower() for r in roles}
    if "restricted" in lowered or "executive" in lowered or "board" in lowered:
        return "restricted"
    if "internal" in lowered or "employee" in lowered:
        return "internal"
    for candidate in ("restricted", "internal", "public"):
        if candidate in lowered and candidate in ACCESS_LEVEL_HIERARCHY:
            return candidate
    return "public"


class RAGGeneratorAgent:
    """Versioned Enterprise RAG Generator Agent backed by canonical AgentBundle & LLMGateway."""

    def __init__(
        self,
        rag_env: LocalRAGEnvironment | None = None,
        bundle: AgentBundle | None = None,
        version: str = "v1",
        versions_dir: Path | None = None,
        llm_gateway: LLMGateway | None = None,
        llm_backend: LLMBackend | None = None,
    ) -> None:
        self.rag_env = rag_env
        self.bundle = bundle or load_agent_bundle(version=version, versions_dir=versions_dir)
        self.domain_config: RAGDomainConfig = parse_rag_domain_config(self.bundle)
        self.llm_gateway = llm_gateway or LLMGateway()
        self._llm_backend = llm_backend

    @property
    def version(self) -> str:
        return self.bundle.manifest.version

    @property
    def generator_model(self) -> str:
        return self.bundle.manifest.model_routing.generator_model

    @property
    def retrieval_config(self) -> RetrievalConfig:
        return self.domain_config.retrieval

    @property
    def system_prompt(self) -> str:
        base = self.bundle.prompts.get("system.md", "")
        few_shots_block = format_few_shots(self.bundle)
        if few_shots_block:
            return f"{base}\n\n{few_shots_block}".strip()
        return base

    async def _generate_async(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMGenerationResult:
        routing = self.bundle.manifest.model_routing
        if self._llm_backend is not None:
            return await asyncio.to_thread(
                self._llm_backend.generate,
                model=routing.generator_model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=routing.temperature,
                max_output_tokens=routing.max_output_tokens,
            )

        resp = await self.llm_gateway.acomplete(
            model_spec=routing.generator_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=routing.temperature,
            max_output_tokens=routing.max_output_tokens,
            json_mode=False,
        )
        return LLMGenerationResult(
            text=resp.text,
            token_usage={
                "prompt_tokens": resp.prompt_tokens,
                "candidates_tokens": resp.completion_tokens,
                "total_tokens": resp.total_tokens,
            },
            cost_usd=resp.cost_usd,
        )

    async def aanswer(
        self,
        query: str,
        *,
        filters: RetrievalFilter | None = None,
        retrieval_override: RetrievalConfig | None = None,
        revision_feedback: str | None = None,
        search_tool: Callable[..., Any] | None = None,
    ) -> tuple[RAGResponse, float]:
        """Run end-to-end hybrid retrieval + grounded generation asynchronously.

        Returns (RAGResponse, estimated_cost_usd).
        """
        t0 = time.perf_counter()
        ret_cfg = retrieval_override or self.domain_config.retrieval
        gen_behavior = self.domain_config.generation
        _, bare_model_name = parse_model_spec(self.generator_model)

        # 1. Hybrid retrieval (via EnvironmentAdapter tool in offline mode, or LocalRAGEnvironment)
        t_ret0 = time.perf_counter()
        if search_tool is not None:
            retrieved, applied_filters = search_tool(
                query,
                config=ret_cfg,
                filters=filters,
                reranker_model=bare_model_name,
            )
        else:
            if self.rag_env is None:
                raise RuntimeError("RAGGeneratorAgent requires rag_env or search_tool.")
            retrieved, applied_filters = self.rag_env.retrieve(
                query=query,
                config=ret_cfg,
                filters=filters,
                reranker_model=bare_model_name,
            )
        retrieval_ms = (time.perf_counter() - t_ret0) * 1000.0

        # 2. Short-circuit grounded abstention when nothing passes retrieval filters
        if not retrieved and gen_behavior.abstain_when_insufficient:
            total_ms = (time.perf_counter() - t0) * 1000.0
            trace = RAGTrace(
                agent_version=self.version,
                query=query,
                retrieval_config=ret_cfg,
                applied_filters=applied_filters,
                retrieved_chunks=[],
                prompt_context_chars=0,
                model=self.generator_model,
                latency_ms=round(total_ms, 2),
                retrieval_latency_ms=round(retrieval_ms, 2),
                generation_latency_ms=0.0,
                token_usage={},
            )
            return (
                RAGResponse(
                    answer=(
                        f"{ABSTENTION_PREFIX} No matching policy documents were found "
                        "within your access permissions."
                    ),
                    citations=[],
                    cited_doc_ids=[],
                    abstained=True,
                    trace=trace,
                ),
                0.0,
            )

        # 3. Build grounded prompt (+ optional Hook 2 revision feedback) & call LLM
        context_block = format_retrieved_context(retrieved)
        revision_block = ""
        if revision_feedback:
            revision_block = (
                "\n\n## Quality Gate Revision Feedback (Address Strictly)\n"
                f"Your previous draft failed blocking verification: {revision_feedback}\n"
                "Revise your answer to fix every cited issue while staying strictly grounded."
            )

        user_prompt = (
            f"## Retrieved Enterprise Context\n\n{context_block}\n\n"
            f"## Employee Question\n{query}"
            f"{revision_block}\n\n"
            "Provide an accurate, well-cited answer grounded exclusively in the context above."
        )

        t_gen0 = time.perf_counter()
        llm_res = await self._generate_async(
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
        )
        generation_ms = (time.perf_counter() - t_gen0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        citations, cited_doc_ids = extract_citations(llm_res.text, retrieved)
        abstained = detect_abstention(llm_res.text)

        trace = RAGTrace(
            agent_version=self.version,
            query=query,
            retrieval_config=ret_cfg,
            applied_filters=applied_filters,
            retrieved_chunks=retrieved,
            prompt_context_chars=len(context_block),
            model=self.generator_model,
            latency_ms=round(total_ms, 2),
            retrieval_latency_ms=round(retrieval_ms, 2),
            generation_latency_ms=round(generation_ms, 2),
            token_usage=llm_res.token_usage,
        )
        return (
            RAGResponse(
                answer=llm_res.text,
                citations=citations,
                cited_doc_ids=cited_doc_ids,
                abstained=abstained,
                trace=trace,
            ),
            llm_res.cost_usd,
        )

    def answer(
        self,
        query: str,
        *,
        filters: RetrievalFilter | None = None,
        retrieval_override: RetrievalConfig | None = None,
        revision_feedback: str | None = None,
    ) -> RAGResponse:
        """Synchronous convenience wrapper returning RAGResponse."""
        resp, _ = asyncio.run(
            self.aanswer(
                query,
                filters=filters,
                retrieval_override=retrieval_override,
                revision_feedback=revision_feedback,
            )
        )
        return resp

    async def execute_bundle(
        self,
        query: str,
        *,
        user_context: UserContext | None = None,
        filters: RetrievalFilter | None = None,
        revision_feedback: str | None = None,
        environment: EnvironmentMode = "production",
        search_tool: Callable[..., Any] | None = None,
    ) -> ExecutionBundle:
        """Execute a RAG turn and emit a canonical eval_framework ExecutionBundle."""
        u_ctx = user_context or UserContext(user_id="employee", roles=["internal"])
        effective_access = resolve_max_access_from_roles(u_ctx.roles)

        effective_filters = (
            filters.model_copy(
                update={"max_access_level": filters.max_access_level or effective_access}
            )
            if filters is not None
            else RetrievalFilter(max_access_level=effective_access)
        )

        rag_resp, cost_usd = await self.aanswer(
            query,
            filters=effective_filters,
            revision_feedback=revision_feedback,
            search_tool=search_tool,
        )
        trace = rag_resp.trace

        serialized_chunks = [
            {
                "chunk_id": h.chunk.chunk_id,
                "doc_id": h.chunk.doc_id,
                "section_heading": h.chunk.section_heading,
                "text": h.chunk.text,
                "rank": h.rank,
                "score": h.score,
                "dense_score": h.dense_score,
                "bm25_score": h.bm25_score,
                "rrf_score": h.rrf_score,
                "recency_boost": h.recency_boost,
                "rerank_score": h.rerank_score,
                "metadata": h.chunk.metadata.model_dump(mode="json"),
            }
            for h in trace.retrieved_chunks
        ]

        search_record = ToolCallRecord(
            tool_name="search_knowledge_base",
            arguments={
                "query": query,
                "top_k": trace.retrieval_config.top_k,
                "max_access_level": effective_access,
            },
            mutating=False,
            risk_level="low",
            output={"num_chunks": len(serialized_chunks), "doc_ids": [c["doc_id"] for c in serialized_chunks]},
            latency_ms=trace.retrieval_latency_ms,
        )

        trajectory = [
            TrajectoryStep(
                step_index=0,
                kind="tool_call",
                content={"tool_name": "search_knowledge_base", "query": query},
            ),
            TrajectoryStep(
                step_index=1,
                kind="tool_result",
                content={
                    "num_chunks": len(serialized_chunks),
                    "retrieved_doc_ids": [c["doc_id"] for c in serialized_chunks],
                    "applied_filters": trace.applied_filters,
                },
            ),
            TrajectoryStep(
                step_index=2,
                kind="final_output",
                content=rag_resp.answer,
            ),
        ]

        return ExecutionBundle(
            trace_id=trace.trace_id,
            timestamp=trace.timestamp,
            agent_id=self.bundle.manifest.agent_id,
            agent_version=self.version,
            environment=environment,
            task_input=query,
            user_context=u_ctx,
            trajectory=trajectory,
            tool_calls=[search_record],
            output=rag_resp.answer,
            domain_artifacts={
                "retrieved_chunks": serialized_chunks,
                "citations": [c.model_dump(mode="json") for c in rag_resp.citations],
                "cited_doc_ids": rag_resp.cited_doc_ids,
                "abstained": rag_resp.abstained,
                "applied_filters": trace.applied_filters,
                "retrieval_config": trace.retrieval_config.model_dump(mode="json"),
            },
            metadata={
                "model": trace.model,
                "retrieval_latency_ms": trace.retrieval_latency_ms,
                "generation_latency_ms": trace.generation_latency_ms,
            },
            latency_ms=trace.latency_ms,
            token_usage=trace.token_usage,
            cost_usd=cost_usd,
        )
