"""Callback-based ExecutionBundleRecorder for LangGraph runs (Phase 4 Wave E — Item E1).

Builds a canonical `ExecutionBundle` purely from structured runtime callbacks
(`on_llm_end`, `on_node_start`, `on_node_end`, `on_tool_start`, `on_tool_end`,
`on_interrupt`, `on_final_output`) without coupling `eval_framework` core to LangGraph.
"""

from __future__ import annotations

import time
from typing import Any

from eval_framework.llm_gateway import LLMCallResponse
from eval_framework.schemas import (
    AgentBundle,
    EnvironmentMode,
    ExecutionBundle,
    TrajectoryStep,
    UserContext,
)


class ExecutionBundleRecorder:
    """Collects LangGraph node/LLM/tool callbacks into a canonical `ExecutionBundle`."""

    def __init__(
        self,
        *,
        agent_bundle: AgentBundle,
        task_input: str,
        user_context: UserContext,
        environment: EnvironmentMode = "production",
        thread_id: str | None = None,
    ) -> None:
        self._t0 = time.perf_counter()
        self.bundle = ExecutionBundle(
            agent_id=agent_bundle.manifest.agent_id,
            agent_version=agent_bundle.manifest.version,
            environment=environment,
            task_input=task_input,
            user_context=user_context,
            metadata={"runtime": "langgraph", "thread_id": thread_id or ""},
        )
        self._planned_actions: int = 0

    def on_node_start(self, node_name: str, state_summary: dict[str, Any] | None = None) -> None:
        self.bundle.trajectory.append(
            TrajectoryStep(
                step_index=len(self.bundle.trajectory),
                kind="thought",
                content={"node": node_name, "event": "start", **(state_summary or {})},
            )
        )

    def on_llm_end(self, response: LLMCallResponse, *, planned_actions: int = 0) -> None:
        prev_prompt = int(self.bundle.token_usage.get("prompt_tokens", 0))
        prev_comp = int(self.bundle.token_usage.get("completion_tokens", 0))
        prev_total = int(self.bundle.token_usage.get("total_tokens", 0))
        self.bundle.token_usage = {
            "prompt_tokens": prev_prompt + response.prompt_tokens,
            "completion_tokens": prev_comp + response.completion_tokens,
            "total_tokens": prev_total + response.total_tokens,
        }
        self.bundle.cost_usd = round(self.bundle.cost_usd + response.cost_usd, 8)
        self._planned_actions += planned_actions

    def on_interrupt(self, payload: dict[str, Any]) -> None:
        self.bundle.hitl_escalated = True
        self.bundle.metadata["hitl_interrupt"] = payload
        self.bundle.trajectory.append(
            TrajectoryStep(
                step_index=len(self.bundle.trajectory),
                kind="gate_check",
                content={"event": "langgraph_interrupt", **payload},
            )
        )

    def on_final_output(self, output: str, *, extra_artifacts: dict[str, Any] | None = None) -> ExecutionBundle:
        self.bundle.output = output
        self.bundle.trajectory.append(
            TrajectoryStep(
                step_index=len(self.bundle.trajectory),
                kind="final_output",
                content=output,
            )
        )
        self.bundle.latency_ms = round((time.perf_counter() - self._t0) * 1000.0, 2)
        self.bundle.domain_artifacts = {
            "actions_planned": self._planned_actions,
            "actions_executed": sum(
                1 for tc in self.bundle.tool_calls if not tc.blocked and tc.error is None
            ),
            "actions_blocked": sum(1 for tc in self.bundle.tool_calls if tc.blocked),
            "api_errors": [tc.error for tc in self.bundle.tool_calls if tc.error],
            **(extra_artifacts or {}),
        }
        return self.bundle
