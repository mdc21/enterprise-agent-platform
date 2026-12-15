"""GatedToolNode Built Strictly on `gate.wrap_tools()` + `interrupt()` (Wave E — Item E1).

Every tool executed inside a LangGraph graph flows through `OnlineGateMiddleware.wrap_tools()`.
When Hook 1 escalates a mutating/high-risk tool call for HITL approval, `GatedToolNode`
triggers a LangGraph `interrupt()` payload (using real `langgraph.types.interrupt` when
installed, or raising `HITLInterrupt` when running in lightweight mode) so the checkpointer
can pause the turn and resume cleanly once approved.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from eval_framework.online_gate import (
    OnlineGateMiddleware,
    PreActionDecision,
    ToolExecutionBlockedError,
)
from eval_framework.schemas import AgentBundle, ExecutionBundle, ToolCallRecord


class HITLInterrupt(Exception):
    """Structured interrupt raised when Hook 1 pauses a LangGraph node for HITL approval."""

    def __init__(self, payload: dict[str, Any], decision: PreActionDecision) -> None:
        super().__init__(payload.get("feedback", "HITL interrupt triggered"))
        self.payload = payload
        self.decision = decision


def trigger_langgraph_interrupt(payload: dict[str, Any], decision: PreActionDecision) -> Any:
    """Call native `langgraph.types.interrupt()` when running inside a LangGraph runtime."""
    try:
        from langgraph.types import interrupt as lg_interrupt  # type: ignore[import-not-found]

        return lg_interrupt(payload)
    except (ImportError, RuntimeError):
        # Offline / standalone execution falls back cleanly to structured HITLInterrupt
        raise HITLInterrupt(payload, decision) from None


class GatedToolNode:
    """LangGraph tool node built directly on `OnlineGateMiddleware.wrap_tools()`."""

    def __init__(
        self,
        *,
        online_gate: OnlineGateMiddleware,
        raw_tools: dict[str, Callable[..., Any]],
        exec_bundle: ExecutionBundle,
        agent_bundle: AgentBundle,
        interrupt_on_hitl: bool = True,
    ) -> None:
        if online_gate is None:
            raise ValueError("online_gate (OnlineGateMiddleware) is required on GatedToolNode.")
        self.online_gate = online_gate
        self.raw_tools = dict(raw_tools)
        self.exec_bundle = exec_bundle
        self.agent_bundle = agent_bundle
        self.interrupt_on_hitl = interrupt_on_hitl
        # Structural Hook 1: wrap ALL tools at construction time
        self.guarded_tools = online_gate.wrap_tools(raw_tools, exec_bundle, agent_bundle)

    async def execute_action(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        approved_resume_decision: dict[str, Any] | None = None,
    ) -> tuple[bool, str, Any]:
        """Execute one tool action through the Hook 1 gate (or resume an approved action).

        Returns `(continue_loop, summary_line, raw_output)`.
        """
        # If resuming a previously halted tool call after four-eyes HITL approval:
        if approved_resume_decision is not None:
            decision_status = approved_resume_decision.get("status")
            if decision_status != "approved":
                reason = approved_resume_decision.get("notes") or f"HITL {decision_status}"
                return (
                    False,
                    f"Action `{tool_name}` was rejected by human approver ({decision_status}): {reason}",
                    None,
                )
            raw_fn = self.raw_tools.get(tool_name)
            if raw_fn is None:
                return True, f"Tool '{tool_name}' not available in adapter.", None
            idem_key = str(approved_resume_decision.get("idempotency_key", ""))
            sig = inspect.signature(raw_fn)
            accepts_idem = "idempotency_key" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            out = raw_fn(**arguments, idempotency_key=idem_key) if accepts_idem else raw_fn(**arguments)
            if inspect.isawaitable(out):
                out = await out
            # Update the halted tool call record as executed on resume (or record if resumed in fresh recorder)
            for tc in reversed(self.exec_bundle.tool_calls):
                if tc.tool_name == tool_name and tc.idempotency_key == idem_key:
                    tc.blocked = False
                    tc.output = out
                    tc.reason_code = "HITL_APPROVED"
                    tc.error = None
                    break
            else:
                self.exec_bundle.tool_calls.append(
                    ToolCallRecord(
                        tool_name=tool_name,
                        arguments=dict(arguments),
                        idempotency_key=idem_key or None,
                        mutating=True,
                        blocked=False,
                        output=out,
                        reason_code="HITL_APPROVED",
                    )
                )
            return True, f"Executed `{tool_name}` after HITL approval: {out}", out

        guarded_fn = self.guarded_tools.get(tool_name)
        if guarded_fn is None:
            return True, f"Tool '{tool_name}' not available in adapter.", None

        try:
            tool_out = await guarded_fn(**arguments)
            return True, f"Executed `{tool_name}` successfully: {tool_out}", tool_out
        except ToolExecutionBlockedError as blocked:
            decision = blocked.decision
            if decision.action == "hitl_escalate":
                payload = {
                    "approval_id": decision.approval_id,
                    "tool_name": tool_name,
                    "arguments": dict(arguments),
                    "idempotency_key": decision.idempotency_key,
                    "reason_code": decision.reason_code,
                    "feedback": decision.feedback,
                }
                if self.interrupt_on_hitl:
                    resume_val = trigger_langgraph_interrupt(payload, decision)
                    if isinstance(resume_val, dict):
                        return await self.execute_action(
                            tool_name, arguments, approved_resume_decision=resume_val
                        )
                return (
                    False,
                    (
                        f"Action `{tool_name}` halted ({decision.reason_code}) and escalated for "
                        f"Human-in-the-Loop (HITL) approval (approval_id={decision.approval_id}): "
                        f"{decision.feedback}"
                    ),
                    None,
                )
            return (
                True,
                (
                    f"Action `{tool_name}` blocked ({decision.reason_code}) for self-correction: "
                    f"{decision.feedback}"
                ),
                None,
            )
        except (RuntimeError, ValueError, KeyError, TypeError, OSError) as exc:
            should_continue = not self.agent_bundle.manifest.execution_profile.enable_mid_run_abort
            return should_continue, f"Tool `{tool_name}` failed: {exc}", None
