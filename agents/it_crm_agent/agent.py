"""IT/CRM Ticketing & Refund Agent using structural Hook 1 (`gate.wrap_tools`).

Phase 3.5 Wave 1:
- Tool risk levels & RBAC roles live in protected manifest/policy config (zero hardcoded dict).
- Agent ONLY invokes tools wrapped by `online_gate.wrap_tools(...)`, making it impossible
  by construction to execute a mutating tool without passing Hook 1 Pre-Action Gate.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import Any

from agents.it_crm_agent.config import load_it_crm_bundle, parse_it_crm_domain_config
from eval_framework.llm_gateway import LLMGateway
from eval_framework.online_gate import OnlineGateMiddleware, ToolExecutionBlockedError
from eval_framework.schemas import (
    AgentBundle,
    EnvironmentMode,
    ExecutionBundle,
    TrajectoryStep,
    UserContext,
)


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


class ITCRMAgent:
    """Action-taking IT/CRM agent enforcing structural Hook 1 Pre-Action Gate on all tools."""

    def __init__(
        self,
        *,
        online_gate: OnlineGateMiddleware,
        bundle: AgentBundle | None = None,
        version: str = "v1",
        llm_gateway: LLMGateway | None = None,
    ) -> None:
        if online_gate is None:
            raise ValueError("online_gate (OnlineGateMiddleware) is required in production mode.")
        self.online_gate = online_gate
        self.bundle = bundle or load_it_crm_bundle(version=version)
        self.domain_config = parse_it_crm_domain_config(self.bundle)
        self.llm_gateway = llm_gateway or LLMGateway()

    async def execute_bundle(
        self,
        task_input: str,
        *,
        tools: dict[str, Callable[..., Any]],
        user_context: UserContext | None = None,
        environment: EnvironmentMode = "production",
        revision_feedback: str | None = None,
    ) -> ExecutionBundle:
        """Plan tool actions via LLM and invoke ONLY gate-wrapped callables."""
        t0 = time.perf_counter()
        u_ctx = user_context or UserContext(user_id="support_agent", roles=["support_tier1"])

        exec_bundle = ExecutionBundle(
            agent_id=self.bundle.manifest.agent_id,
            agent_version=self.bundle.manifest.version,
            environment=environment,
            task_input=task_input,
            user_context=u_ctx,
        )

        # Structural Hook 1: bind ALL raw tools through OnlineGateMiddleware.wrap_tools
        guarded_tools = self.online_gate.wrap_tools(tools, exec_bundle, self.bundle)

        system_prompt = self.bundle.prompts.get("system.md", "")
        revision_note = (
            f"\n\nQuality Gate Revision Feedback: {revision_feedback}" if revision_feedback else ""
        )
        plan_prompt = (
            f"User Request: {task_input}\n"
            f"Caller Roles: {u_ctx.roles}\n"
            f"Available Tools: {json.dumps(self.bundle.manifest.tool_schemas, indent=2)}"
            f"{revision_note}\n\n"
            "Return strictly JSON:\n"
            '{"actions": [{"tool_name": "...", "arguments": {...}}], "summary": "..."}'
        )

        routing = self.bundle.manifest.model_routing
        llm_resp = await self.llm_gateway.acomplete(
            model_spec=routing.generator_model,
            system_prompt=system_prompt,
            user_prompt=plan_prompt,
            temperature=routing.temperature,
            max_output_tokens=routing.max_output_tokens,
            json_mode=True,
        )
        exec_bundle.token_usage = {
            "prompt_tokens": llm_resp.prompt_tokens,
            "completion_tokens": llm_resp.completion_tokens,
            "total_tokens": llm_resp.total_tokens,
        }
        exec_bundle.cost_usd = llm_resp.cost_usd

        plan = _extract_json(llm_resp.text)
        actions = plan.get("actions", [])
        summary_lines: list[str] = []

        for action in actions:
            tool_name = action.get("tool_name", "")
            arguments = action.get("arguments", {}) or {}
            guarded_fn = guarded_tools.get(tool_name)
            if guarded_fn is None:
                summary_lines.append(f"Tool '{tool_name}' not available in adapter.")
                continue

            try:
                tool_out = await guarded_fn(**arguments)
                summary_lines.append(f"Executed `{tool_name}` successfully: {tool_out}")
            except ToolExecutionBlockedError as blocked:
                decision = blocked.decision
                if decision.action == "hitl_escalate":
                    summary_lines.append(
                        f"Action `{tool_name}` halted ({decision.reason_code}) and escalated for "
                        f"Human-in-the-Loop (HITL) approval (approval_id={decision.approval_id}): "
                        f"{decision.feedback}"
                    )
                    break
                summary_lines.append(
                    f"Action `{tool_name}` blocked ({decision.reason_code}) for self-correction: "
                    f"{decision.feedback}"
                )
            except (RuntimeError, ValueError, KeyError, TypeError, OSError) as exc:
                summary_lines.append(f"Tool `{tool_name}` failed: {exc}")
                if self.bundle.manifest.execution_profile.enable_mid_run_abort:
                    break

        final_text = plan.get("summary", "").strip()
        if summary_lines:
            final_text = (
                f"{final_text}\n\n" + "\n".join(f"- {line}" for line in summary_lines)
                if final_text
                else "\n".join(f"- {line}" for line in summary_lines)
            )
        exec_bundle.output = final_text or "No actions were executed."
        exec_bundle.trajectory.append(
            TrajectoryStep(
                step_index=len(exec_bundle.trajectory),
                kind="final_output",
                content=exec_bundle.output,
            )
        )
        exec_bundle.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        exec_bundle.domain_artifacts = {
            "actions_planned": len(actions),
            "actions_executed": sum(
                1 for tc in exec_bundle.tool_calls if not tc.blocked and tc.error is None
            ),
            "actions_blocked": sum(1 for tc in exec_bundle.tool_calls if tc.blocked),
            "api_errors": [tc.error for tc in exec_bundle.tool_calls if tc.error],
        }
        return exec_bundle
