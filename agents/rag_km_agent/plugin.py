"""AgentPlugin entry-point registration for rag_km_agent (Phase 4 Wave A — Item A1)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from agents.rag_km_agent.config import (
    AGENT_ROOT,
    DEFAULT_DATASETS_DIR,
    DEFAULT_PERSIST_DIR,
    load_agent_bundle,
    parse_rag_domain_config,
)
from agents.rag_km_agent.embeddings import build_embedding_provider
from agents.rag_km_agent.fixer_plugins import build_rag_fixer_registry
from agents.rag_km_agent.generator import RAGGeneratorAgent
from agents.rag_km_agent.local_rag import LocalRAGEnvironment, RAGSnapshotAdapter
from agents.rag_km_agent.models import RetrievalFilter
from agents.rag_km_agent.verifiers import build_rag_verifier_registry
from eval_framework.contracts import AgentTurnCallback, OfflineAgentExecutor
from eval_framework.llm_gateway import LLMGateway
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.registry import AgentPlugin
from eval_framework.schemas import AgentBundle, BenchmarkTask, ExecutionBundle, UserContext


def _create_adapter(bundle: AgentBundle, backend: str | None = None) -> RAGSnapshotAdapter:
    domain_cfg = parse_rag_domain_config(bundle)
    provider = build_embedding_provider(
        backend=backend or os.getenv("RAG_EMBEDDING_BACKEND") or "local_hash",
        model=domain_cfg.embedding.model,
        output_dimensionality=domain_cfg.embedding.dimensions,
    )
    return RAGSnapshotAdapter(
        embedding_provider=provider,
        retrieval_config=domain_cfg.retrieval,
    )


def _create_offline_executor(
    gateway: LLMGateway,
    online_gate: OnlineGateMiddleware | None = None,
) -> OfflineAgentExecutor:
    async def _exec(
        agent_bundle: AgentBundle,
        task: BenchmarkTask,
        tools: dict[str, Any],
    ) -> ExecutionBundle:
        agent = RAGGeneratorAgent(bundle=agent_bundle, llm_gateway=gateway)
        return await agent.execute_bundle(
            task.query,
            user_context=task.user_context,
            environment="offline_eval",
            search_tool=tools["search_knowledge_base"],
        )

    return _exec


def _create_online_runner(
    bundle: AgentBundle,
    gateway: LLMGateway,
    online_gate: OnlineGateMiddleware,
    user_context: UserContext,
    request_params: dict[str, Any],
) -> AgentTurnCallback:
    rag_env = request_params.get("rag_env")
    if rag_env is None:
        domain_cfg = parse_rag_domain_config(bundle)
        provider = build_embedding_provider(
            backend=request_params.get("backend") or os.getenv("RAG_EMBEDDING_BACKEND"),
            model=domain_cfg.embedding.model,
            output_dimensionality=domain_cfg.embedding.dimensions,
        )
        persist_dir = Path(os.getenv("RAG_PERSIST_DIR") or DEFAULT_PERSIST_DIR)
        rag_env = LocalRAGEnvironment(embedding_provider=provider, persist_dir=persist_dir)

    filters = RetrievalFilter(
        departments=[request_params["department"]] if request_params.get("department") else None,
        include_deprecated=True if request_params.get("include_deprecated") else None,
    )
    agent = RAGGeneratorAgent(rag_env=rag_env, bundle=bundle, llm_gateway=gateway)

    async def _run_turn(task_input: str, feedback: str | None, attempt: int) -> ExecutionBundle:
        return await agent.execute_bundle(
            task_input,
            user_context=user_context,
            filters=filters,
            revision_feedback=feedback,
            environment="production",
        )

    return _run_turn


def get_plugin() -> AgentPlugin:
    """Entry-point factory registered under `eval_framework.agents`."""
    return AgentPlugin(
        agent_id="rag_km_agent",
        agent_dir=AGENT_ROOT,
        datasets_dir=DEFAULT_DATASETS_DIR,
        description="Enterprise RAG Knowledge Management Agent (Reference Impl #1).",
        load_bundle=load_agent_bundle,
        create_adapter=_create_adapter,
        create_offline_executor=_create_offline_executor,
        create_online_runner=_create_online_runner,
        build_verifier_registry=build_rag_verifier_registry,
        build_fixer_registry=build_rag_fixer_registry,
    )
