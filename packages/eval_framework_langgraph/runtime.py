"""LangGraph Runtime Orchestrator & `create_langgraph_run_agent` Factory (Wave E — Item E1).

Key Architectural Guarantee:
- Graph topology (`plan -> execute_tools -> synthesize`) is FIXED in code; the Fixer Agent
  ONLY patches `AgentBundle` content (prompts, domain_config, few-shots, tool descriptions),
  NEVER graph topology.
- Uses real `langgraph.graph.StateGraph` when `langgraph` is installed (`[langgraph]` extra),
  and provides an identical async state-graph runner when running offline without `langgraph`.
- Wires `GatedToolNode` + `ExecutionBundleRecorder` + `ApprovalTableCheckpointer` so HITL
  pauses via `interrupt()` and resumes cleanly after four-eyes approval in `approvals`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any, TypedDict
from uuid import uuid4

from eval_framework.contracts import AgentTurnCallback
from eval_framework.llm_gateway import LLMGateway
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.schemas import (
    AgentBundle,
    EnvironmentMode,
    ExecutionBundle,
    UserContext,
)
from eval_framework_langgraph.checkpointer import ApprovalTableCheckpointer
from eval_framework_langgraph.recorder import ExecutionBundleRecorder
from eval_framework_langgraph.tool_node import GatedToolNode, HITLInterrupt


class AgentGraphState(TypedDict, total=False):
    task_input: str
    revision_feedback: str | None
    actions: list[dict[str, Any]]
    action_index: int
    summary: str
    summary_lines: list[str]
    final_output: str
    interrupted: bool
    approval_id: str | None


def _extract_json(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class LangGraphAgentRunner:
    """Fixed-topology LangGraph agent runner with Hook 1 GatedToolNode & HITL resume."""

    def __init__(
        self,
        *,
        agent_bundle: AgentBundle,
        online_gate: OnlineGateMiddleware,
        llm_gateway: LLMGateway,
        checkpointer: ApprovalTableCheckpointer | None = None,
        interrupt_on_hitl: bool = True,
    ) -> None:
        self.agent_bundle = agent_bundle
        self.online_gate = online_gate
        self.llm_gateway = llm_gateway
        self.checkpointer = checkpointer or ApprovalTableCheckpointer(online_gate.trace_store)
        self.interrupt_on_hitl = interrupt_on_hitl

    async def _node_plan(
        self,
        state: AgentGraphState,
        *,
        recorder: ExecutionBundleRecorder,
        user_context: UserContext,
    ) -> AgentGraphState:
        recorder.on_node_start("plan")
        system_prompt = self.agent_bundle.prompts.get("system.md", "")
        rev = state.get("revision_feedback")
        revision_note = f"\n\nQuality Gate Revision Feedback: {rev}" if rev else ""
        plan_prompt = (
            f"User Request: {state['task_input']}\n"
            f"Caller Roles: {user_context.roles}\n"
            f"Available Tools: {json.dumps(self.agent_bundle.manifest.tool_schemas, indent=2)}"
            f"{revision_note}\n\n"
            "Return strictly JSON:\n"
            '{"actions": [{"tool_name": "...", "arguments": {...}}], "summary": "..."}'
        )
        routing = self.agent_bundle.manifest.model_routing
        llm_resp = await self.llm_gateway.acomplete(
            model_spec=routing.generator_model,
            system_prompt=system_prompt,
            user_prompt=plan_prompt,
            temperature=routing.temperature,
            max_output_tokens=routing.max_output_tokens,
            json_mode=True,
        )
        plan = _extract_json(llm_resp.text)
        actions = list(plan.get("actions", []))
        recorder.on_llm_end(llm_resp, planned_actions=len(actions))
        return {
            **state,
            "actions": actions,
            "action_index": 0,
            "summary": str(plan.get("summary", "")).strip(),
            "summary_lines": [],
            "interrupted": False,
            "approval_id": None,
        }

    async def _node_execute_tools(
        self,
        state: AgentGraphState,
        *,
        tool_node: GatedToolNode,
        recorder: ExecutionBundleRecorder,
        thread_id: str,
        resume_approval: dict[str, Any] | None = None,
    ) -> AgentGraphState:
        recorder.on_node_start("execute_tools", {"start_index": state.get("action_index", 0)})
        actions = list(state.get("actions", []))
        lines = list(state.get("summary_lines", []))
        idx = int(state.get("action_index", 0))
        pending_resume = resume_approval

        while idx < len(actions):
            action = actions[idx]
            tool_name = str(action.get("tool_name", ""))
            arguments = dict(action.get("arguments", {}) or {})
            try:
                cont, line, _out = await tool_node.execute_action(
                    tool_name,
                    arguments,
                    approved_resume_decision=pending_resume,
                )
                pending_resume = None
                lines.append(line)
                idx += 1
                if not cont:
                    break
            except HITLInterrupt as hitl:
                approval_id = str(hitl.payload.get("approval_id") or "")
                recorder.on_interrupt(hitl.payload)
                lines.append(
                    f"Action `{tool_name}` halted ({hitl.decision.reason_code}) and escalated for "
                    f"Human-in-the-Loop (HITL) approval (approval_id={approval_id}): "
                    f"{hitl.decision.feedback}"
                )
                paused_state: AgentGraphState = {
                    **state,
                    "action_index": idx,
                    "summary_lines": lines,
                    "interrupted": True,
                    "approval_id": approval_id,
                }
                if approval_id:
                    self.checkpointer.save_interrupt(
                        thread_id=thread_id,
                        approval_id=approval_id,
                        next_node="execute_tools",
                        state=dict(paused_state),
                        interrupt_payload=hitl.payload,
                    )
                return paused_state

        return {
            **state,
            "action_index": idx,
            "summary_lines": lines,
            "interrupted": False,
        }

    @staticmethod
    async def _node_synthesize(
        state: AgentGraphState,
        *,
        recorder: ExecutionBundleRecorder,
    ) -> AgentGraphState:
        recorder.on_node_start("synthesize")
        summary = str(state.get("summary", "")).strip()
        lines = list(state.get("summary_lines", []))
        if lines:
            final_text = (
                f"{summary}\n\n" + "\n".join(f"- {line}" for line in lines)
                if summary
                else "\n".join(f"- {line}" for line in lines)
            )
        else:
            final_text = summary or "No actions were executed."
        recorder.on_final_output(final_text)
        return {**state, "final_output": final_text}

    async def execute_turn(
        self,
        task_input: str,
        *,
        tools: dict[str, Callable[..., Any]],
        user_context: UserContext | None = None,
        environment: EnvironmentMode = "production",
        revision_feedback: str | None = None,
        thread_id: str | None = None,
    ) -> ExecutionBundle:
        """Execute a full fixed-topology graph turn (`plan -> execute_tools -> synthesize`)."""
        u_ctx = user_context or UserContext(user_id="support_agent", roles=["support_tier1"])
        tid = thread_id or f"lg-{uuid4().hex[:12]}"
        recorder = ExecutionBundleRecorder(
            agent_bundle=self.agent_bundle,
            task_input=task_input,
            user_context=u_ctx,
            environment=environment,
            thread_id=tid,
        )
        tool_node = GatedToolNode(
            online_gate=self.online_gate,
            raw_tools=tools,
            exec_bundle=recorder.bundle,
            agent_bundle=self.agent_bundle,
            interrupt_on_hitl=self.interrupt_on_hitl,
        )

        initial: AgentGraphState = {
            "task_input": task_input,
            "revision_feedback": revision_feedback,
        }

        # Use native langgraph.graph.StateGraph when installed; otherwise identical async flow
        try:
            from langgraph.graph import END, StateGraph  # type: ignore[import-not-found]

            graph = StateGraph(AgentGraphState)

            async def _n_plan(st: AgentGraphState) -> AgentGraphState:
                return await self._node_plan(st, recorder=recorder, user_context=u_ctx)

            async def _n_tools(st: AgentGraphState) -> AgentGraphState:
                return await self._node_execute_tools(
                    st, tool_node=tool_node, recorder=recorder, thread_id=tid
                )

            async def _n_synth(st: AgentGraphState) -> AgentGraphState:
                return await self._node_synthesize(st, recorder=recorder)

            graph.add_node("plan", _n_plan)
            graph.add_node("execute_tools", _n_tools)
            graph.add_node("synthesize", _n_synth)
            graph.set_entry_point("plan")
            graph.add_edge("plan", "execute_tools")
            graph.add_edge("execute_tools", "synthesize")
            graph.add_edge("synthesize", END)
            compiled = graph.compile()
            await compiled.ainvoke(initial)
        except ImportError:
            st = await self._node_plan(initial, recorder=recorder, user_context=u_ctx)
            st = await self._node_execute_tools(
                st, tool_node=tool_node, recorder=recorder, thread_id=tid
            )
            await self._node_synthesize(st, recorder=recorder)

        return recorder.bundle

    async def resume_from_approval(
        self,
        approval_id: str,
        *,
        tools: dict[str, Callable[..., Any]],
        user_context: UserContext | None = None,
        environment: EnvironmentMode = "production",
    ) -> ExecutionBundle:
        """Resume a HITL-paused LangGraph thread after approval in the `approvals` table."""
        ckpt = self.checkpointer.get_by_approval(approval_id)
        if ckpt is None:
            raise KeyError(f"No LangGraph checkpoint found for approval '{approval_id}'.")

        approval = await self.checkpointer.verify_approval_for_resume(approval_id)
        u_ctx = user_context or UserContext(
            user_id=approval.requester_id, roles=list(approval.requester_roles)
        )
        recorder = ExecutionBundleRecorder(
            agent_bundle=self.agent_bundle,
            task_input=str(ckpt.state.get("task_input", "")),
            user_context=u_ctx,
            environment=environment,
            thread_id=ckpt.thread_id,
        )
        # Keep the same trace_id so resumed state appends revision 2 of the original trace!
        recorder.bundle.trace_id = approval.trace_id
        tool_node = GatedToolNode(
            online_gate=self.online_gate,
            raw_tools=tools,
            exec_bundle=recorder.bundle,
            agent_bundle=self.agent_bundle,
            interrupt_on_hitl=self.interrupt_on_hitl,
        )

        # Resume from exact paused action index with the authoritative approval decision
        resume_state: AgentGraphState = {
            **ckpt.state,
            "summary_lines": [
                line
                for line in ckpt.state.get("summary_lines", [])
                if f"approval_id={approval_id}" not in line
            ],
        }
        st = await self._node_execute_tools(
            resume_state,
            tool_node=tool_node,
            recorder=recorder,
            thread_id=ckpt.thread_id,
            resume_approval={
                "status": approval.status,
                "idempotency_key": approval.idempotency_key,
                "notes": approval.decision_notes,
            },
        )
        await self._node_synthesize(st, recorder=recorder)
        self.checkpointer.mark_resumed(ckpt.thread_id)

        if approval.status == "approved":
            await self.online_gate.trace_store.amark_approval_executed(
                approval_id,
                actor_id=approval.decided_by or "langgraph_resume",
                result={"resumed_thread_id": ckpt.thread_id, "output": recorder.bundle.output},
            )
        await self.online_gate.trace_store.asave_trace(recorder.bundle)
        return recorder.bundle


def create_langgraph_run_agent(
    *,
    agent_bundle: AgentBundle,
    online_gate: OnlineGateMiddleware,
    llm_gateway: LLMGateway,
    tools_factory: Callable[[], dict[str, Callable[..., Any]]],
    user_context: UserContext,
    environment: EnvironmentMode = "production",
    checkpointer: ApprovalTableCheckpointer | None = None,
    interrupt_on_hitl: bool = True,
) -> AgentTurnCallback:
    """Factory returning a formal `AgentTurnCallback` backed by `LangGraphAgentRunner`.

    The Fixer Agent patches `AgentBundle` content ONLY (prompts, domain_config, few-shots,
    tool descriptions); graph topology stays immutable.
    """
    runner = LangGraphAgentRunner(
        agent_bundle=agent_bundle,
        online_gate=online_gate,
        llm_gateway=llm_gateway,
        checkpointer=checkpointer,
        interrupt_on_hitl=interrupt_on_hitl,
    )

    async def _run_agent(
        task_input: str,
        feedback: str | None,
        attempt: int,
    ) -> ExecutionBundle:
        tools = tools_factory()
        return await runner.execute_turn(
            task_input,
            tools=tools,
            user_context=user_context,
            environment=environment,
            revision_feedback=feedback,
        )

    return _run_agent
