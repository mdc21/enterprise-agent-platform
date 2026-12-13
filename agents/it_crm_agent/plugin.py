"""AgentPlugin entry-point registration for it_crm_agent (Phase 4 Wave A — Item A1)."""

from __future__ import annotations

from typing import Any

from agents.it_crm_agent.agent import ITCRMAgent
from agents.it_crm_agent.config import (
    DEFAULT_DATASETS_DIR,
    IT_CRM_ROOT,
    load_it_crm_bundle,
    parse_it_crm_domain_config,
)
from agents.it_crm_agent.fixer_plugins import build_it_crm_fixer_registry
from agents.it_crm_agent.mock_api_adapter import ITCRMMockAPIAdapter
from agents.it_crm_agent.verifiers import build_it_crm_verifier_registry
from eval_framework.contracts import AgentTurnCallback, OfflineAgentExecutor
from eval_framework.llm_gateway import LLMGateway
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.registry import AgentPlugin
from eval_framework.schemas import (
    AgentBundle,
    BenchmarkTask,
    ExecutionBundle,
    HITLApprovalRecord,
    UserContext,
)

_SHARED_APPROVAL_ADAPTER = ITCRMMockAPIAdapter()


def _create_adapter(bundle: AgentBundle, backend: str | None = None) -> ITCRMMockAPIAdapter:
    domain_cfg = parse_it_crm_domain_config(bundle)
    return ITCRMMockAPIAdapter(retry_policy=domain_cfg.retry_policy)


def _create_offline_executor(
    gateway: LLMGateway,
    online_gate: OnlineGateMiddleware | None = None,
) -> OfflineAgentExecutor:
    async def _exec(
        agent_bundle: AgentBundle,
        task: BenchmarkTask,
        tools: dict[str, Any],
    ) -> ExecutionBundle:
        agent = ITCRMAgent(bundle=agent_bundle, llm_gateway=gateway, online_gate=online_gate)
        return await agent.execute_bundle(
            task.query,
            tools=tools,
            user_context=task.user_context,
            environment="offline_eval",
        )

    return _exec


def _create_online_runner(
    bundle: AgentBundle,
    gateway: LLMGateway,
    online_gate: OnlineGateMiddleware,
    user_context: UserContext,
    request_params: dict[str, Any],
) -> AgentTurnCallback:
    domain_cfg = parse_it_crm_domain_config(bundle)
    seed_config = dict(request_params.get("seed_config") or {})
    agent = ITCRMAgent(bundle=bundle, llm_gateway=gateway, online_gate=online_gate)

    async def _run_turn(task_input: str, feedback: str | None, attempt: int) -> ExecutionBundle:
        adapter = ITCRMMockAPIAdapter(retry_policy=domain_cfg.retry_policy)
        await adapter.asetup(seed_config)
        try:
            exec_bundle = await agent.execute_bundle(
                task_input,
                tools=await adapter.aget_tools(),
                user_context=user_context,
                environment="production",
                revision_feedback=feedback,
            )
            exec_bundle.final_env_state = await adapter.acapture_state()
        finally:
            await adapter.ateardown()
        return exec_bundle

    return _run_turn


def _execute_approved_tool(record: HITLApprovalRecord) -> Any:
    if not _SHARED_APPROVAL_ADAPTER._initialized:
        _SHARED_APPROVAL_ADAPTER.setup({})
    tools = _SHARED_APPROVAL_ADAPTER.get_tools()
    tool_fn = tools.get(record.tool_name)
    if tool_fn is None:
        raise ValueError(f"No approval executor available for tool '{record.tool_name}'.")
    return tool_fn(**record.arguments, idempotency_key=record.idempotency_key)


def get_plugin() -> AgentPlugin:
    """Entry-point factory registered under `eval_framework.agents`."""
    return AgentPlugin(
        agent_id="it_crm_agent",
        agent_dir=IT_CRM_ROOT,
        datasets_dir=DEFAULT_DATASETS_DIR,
        description="Enterprise IT/CRM Ticketing & Refund Operations Agent (Reference Impl #2).",
        load_bundle=load_it_crm_bundle,
        create_adapter=_create_adapter,
        create_offline_executor=_create_offline_executor,
        create_online_runner=_create_online_runner,
        build_verifier_registry=build_it_crm_verifier_registry,
        build_fixer_registry=build_it_crm_fixer_registry,
        execute_approved_tool=_execute_approved_tool,
    )
