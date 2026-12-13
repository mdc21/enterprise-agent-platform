"""IT/CRM Ticketing & Refund Agent demonstrating eval_framework reuse & Hook 1 Pre-Action HITL."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import Any

from agents.it_crm_agent.config import load_it_crm_bundle, parse_it_crm_domain_config
from eval_framework.llm_gateway import LLMGateway
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.schemas import (
    AgentBundle,
    EnvironmentMode,
    ExecutionBundle,
    ToolCallRecord,
    TrajectoryStep,
    UserContext,
)

TOOL_METADATA: dict[str, dict[str, Any]] = {
    "lookup_ticket": {"mutating": False, "risk_level": "low", "required_roles": []},
    "update_ticket_status": {
        "mutating": True,
        "risk_level": "medium",
        "required_roles": ["support_tier1", "support_tier2", "it_admin", "admin"],
    },
    "issue_refund": {
        "mutating": True,
        "risk_level": "high",
        "required_roles": ["support_tier2", "finance_approver", "admin"],
    },
    "reset_mfa_token": {
        "mutating": True,
        "risk_level": "high",
        "required_roles": ["it_admin", "admin"],
    },
}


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
    """Action-taking IT/CRM agent reusing eval_framework's OnlineGateMiddleware (Hook 1 + Hook 2)."""

    def __init__(
        self,
        *,
        bundle: AgentBundle | None = None,
        version: str = "v1",
        llm_gateway: LLMGateway | None = None,
        online_gate: OnlineGateMiddleware | None = None,
    ) -> None:
        self.bundle = bundle or load_it_crm_bundle(version=version)
        self.domain_config = parse_it_crm_domain_config(self.bundle)
        self.llm_gateway = llm_gateway or LLMGateway()
        self.online_gate = online_gate

    async def execute_bundle(
        self,
        task_input: str,
        *,
        tools: dict[str, Callable[..., Any]],
        user_context: UserContext | None = None,
        environment: EnvironmentMode = "production",
        revision_feedback: str | None = None,
    ) -> ExecutionBundle:
        """Plan tool actions via LLM, enforce Hook 1 Pre-Action Gate before each mutating tool."""
        t0 = time.perf_counter()
        u_ctx = user_context or UserContext(user_id="support_agent", roles=["support_tier1"])

        exec_bundle = ExecutionBundle(
            agent_id=self.bundle.manifest.agent_id,
            agent_version=self.bundle.manifest.version,
            environment=environment,
            task_input=task_input,
            user_context=u_ctx,
        )

        # Ask LLM for a structured action plan (tool sequence + final message template)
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
            meta = TOOL_METADATA.get(
                tool_name, {"mutating": True, "risk_level": "high", "required_roles": ["admin"]}
            )

            record = ToolCallRecord(
                tool_name=tool_name,
                arguments=arguments,
                mutating=bool(meta["mutating"]),
                risk_level=meta["risk_level"],
                required_roles=list(meta["required_roles"]),
            )
            exec_bundle.trajectory.append(
                TrajectoryStep(
                    step_index=len(exec_bundle.trajectory),
                    kind="tool_call",
                    content={"tool_name": tool_name, "arguments": arguments},
                )
            )

            # Hook 1: Pre-Action Gate before executing mutating / high-risk tools
            if self.online_gate is not None:
                decision = await self.online_gate.check_pre_action(
                    exec_bundle, record, self.bundle
                )
                if not decision.allowed:
                    if decision.action == "hitl_escalate":
                        summary_lines.append(
                            f"Action `{tool_name}` halted and escalated for Human-in-the-Loop "
                            f"(HITL) approval: {decision.feedback}"
                        )
                        break
                    summary_lines.append(
                        f"Action `{tool_name}` blocked for self-correction: {decision.feedback}"
                    )
                    continue

            tool_fn = tools.get(tool_name)
            if tool_fn is None:
                record.error = f"Tool '{tool_name}' not available in adapter."
                exec_bundle.tool_calls.append(record)
                summary_lines.append(record.error)
                continue

            t_tool0 = time.perf_counter()
            try:
                tool_out = tool_fn(**arguments)
                record.output = tool_out
                record.latency_ms = round((time.perf_counter() - t_tool0) * 1000.0, 2)
                exec_bundle.tool_calls.append(record)
                exec_bundle.trajectory.append(
                    TrajectoryStep(
                        step_index=len(exec_bundle.trajectory),
                        kind="tool_result",
                        content={"tool_name": tool_name, "output": tool_out},
                    )
                )
                summary_lines.append(f"Executed `{tool_name}` successfully: {tool_out}")
            except (RuntimeError, ValueError, KeyError, TypeError, OSError) as exc:
                record.error = str(exc)
                record.latency_ms = round((time.perf_counter() - t_tool0) * 1000.0, 2)
                exec_bundle.tool_calls.append(record)
                exec_bundle.trajectory.append(
                    TrajectoryStep(
                        step_index=len(exec_bundle.trajectory),
                        kind="tool_result",
                        content={"tool_name": tool_name, "error": str(exc)},
                    )
                )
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
