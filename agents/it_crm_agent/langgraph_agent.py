"""IT/CRM Ticketing & Refund Agent Reimplemented on `eval_framework_langgraph` (Wave E — E1).

Shares the exact same `AgentBundle`, `MockCRMAPIAdapter`, `OnlineGateMiddleware`,
and VerifierEngine as the native `ITCRMAgent` so the parity test can verify identical
tool-call records, final environment state, and verifier verdicts — plus full HITL
`interrupt()` -> `approvals` table -> resume execution!
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from agents.it_crm_agent.config import load_it_crm_bundle
from eval_framework.llm_gateway import LLMGateway
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.schemas import (
    AgentBundle,
    EnvironmentMode,
    ExecutionBundle,
    UserContext,
)
from eval_framework_langgraph import (
    ApprovalTableCheckpointer,
    LangGraphAgentRunner,
    create_langgraph_run_agent,
)


class LangGraphITCRMAgent:
    """LangGraph-powered IT/CRM agent built on GatedToolNode + ApprovalTableCheckpointer."""

    def __init__(
        self,
        *,
        online_gate: OnlineGateMiddleware,
        bundle: AgentBundle | None = None,
        version: str = "v1",
        llm_gateway: LLMGateway | None = None,
        checkpointer: ApprovalTableCheckpointer | None = None,
        interrupt_on_hitl: bool = True,
    ) -> None:
        self.online_gate = online_gate
        self.bundle = bundle or load_it_crm_bundle(version=version)
        self.llm_gateway = llm_gateway or LLMGateway()
        self.checkpointer = checkpointer or ApprovalTableCheckpointer(online_gate.trace_store)
        self.runner = LangGraphAgentRunner(
            agent_bundle=self.bundle,
            online_gate=self.online_gate,
            llm_gateway=self.llm_gateway,
            checkpointer=self.checkpointer,
            interrupt_on_hitl=interrupt_on_hitl,
        )

    async def execute_bundle(
        self,
        task_input: str,
        *,
        tools: dict[str, Callable[..., Any]],
        user_context: UserContext | None = None,
        environment: EnvironmentMode = "production",
        revision_feedback: str | None = None,
        thread_id: str | None = None,
    ) -> ExecutionBundle:
        return await self.runner.execute_turn(
            task_input,
            tools=tools,
            user_context=user_context,
            environment=environment,
            revision_feedback=revision_feedback,
            thread_id=thread_id,
        )

    async def resume_from_approval(
        self,
        approval_id: str,
        *,
        tools: dict[str, Callable[..., Any]],
        user_context: UserContext | None = None,
        environment: EnvironmentMode = "production",
    ) -> ExecutionBundle:
        return await self.runner.resume_from_approval(
            approval_id,
            tools=tools,
            user_context=user_context,
            environment=environment,
        )

    def as_run_agent(
        self,
        *,
        tools_factory: Callable[[], dict[str, Callable[..., Any]]],
        user_context: UserContext,
        environment: EnvironmentMode = "production",
    ):
        return create_langgraph_run_agent(
            agent_bundle=self.bundle,
            online_gate=self.online_gate,
            llm_gateway=self.llm_gateway,
            tools_factory=tools_factory,
            user_context=user_context,
            environment=environment,
            checkpointer=self.checkpointer,
            interrupt_on_hitl=self.runner.interrupt_on_hitl,
        )
