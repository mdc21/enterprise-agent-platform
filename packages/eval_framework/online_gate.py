"""Online Runtime Quality Gates (Pre-Action & Pre-Delivery) + Async Grading Plane.

Implements Functional Spec Section 3 & Tech Spec Section 1.A-B:
- Hook 1 (Pre-Action Gate): Tool-call interception before mutating/high-risk tool calls,
  validating parameters, policy limits, RBAC permissions, with self-correct or HITL escalation.
- Hook 2 (Pre-Delivery Gate): Synchronous blocking verifiers before user delivery, injecting
  verifier explanations for up to K self-correction retries before safe fallback.
- Stage 2 (Async Post-Delivery Grading): Non-blocking background verification + Regression
  Candidate Queue capture when cumulative reward < 0.70 or fallback/HITL triggered.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from pydantic import BaseModel

from eval_framework.schemas import (
    AgentBundle,
    EvaluationRecord,
    ExecutionBundle,
    RegressionCandidate,
    ToolCallRecord,
    TrajectoryStep,
    VerifierResult,
)
from eval_framework.trace_store import TraceStore
from eval_framework.verifier_engine import VerifierEngine

logger = logging.getLogger(__name__)

SAFE_FALLBACK_MESSAGE = (
    "I could not verify a policy-compliant, fully grounded answer within safety thresholds. "
    "Please consult the relevant corporate policy owner or rephrase your question."
)


class PreActionDecision(BaseModel):
    """Decision returned by Hook 1 (Pre-Action Gate)."""

    allowed: bool
    action: Literal["allow", "self_correct", "hitl_escalate"] = "allow"
    feedback: str = ""
    eval_record: EvaluationRecord | None = None


class OnlineGateOutcome(BaseModel):
    """Complete result of running an agent turn through OnlineGateMiddleware."""

    bundle: ExecutionBundle
    pre_delivery_eval: EvaluationRecord
    delivered_output: str
    fallback_triggered: bool = False
    retries_used: int = 0
    async_eval_scheduled: bool = False


AgentTurnCallback = Callable[[str, str | None, int], Awaitable[ExecutionBundle]]


def _validate_tool_call_deterministic(
    tool_call: ToolCallRecord,
    bundle: ExecutionBundle,
    agent_bundle: AgentBundle,
) -> VerifierResult:
    """Built-in deterministic Pre-Action check for RBAC roles, required params, and policy limits."""
    reasons: list[str] = []
    score = 1.0

    # 1. RBAC permission check
    if tool_call.required_roles:
        user_roles = {r.lower() for r in bundle.user_context.roles}
        req_roles = {r.lower() for r in tool_call.required_roles}
        if not (user_roles & req_roles):
            reasons.append(
                f"RBAC violation: user roles {sorted(user_roles)} lack required roles "
                f"{sorted(req_roles)} for tool '{tool_call.tool_name}'."
            )
            score = 0.0

    # 2. Schema / required parameter & numeric policy limit check from manifest.tool_schemas
    schema = agent_bundle.manifest.tool_schemas.get(tool_call.tool_name, {})
    required_params = schema.get("required_params", [])
    for param in required_params:
        if param not in tool_call.arguments or tool_call.arguments[param] is None:
            reasons.append(f"Missing required parameter '{param}' for tool '{tool_call.tool_name}'.")
            score = min(score, 0.2)

    policy_limits: dict[str, Any] = schema.get("policy_limits", {})
    for param, max_val in policy_limits.items():
        if param in tool_call.arguments:
            try:
                if float(tool_call.arguments[param]) > float(max_val):
                    reasons.append(
                        f"Policy limit exceeded: '{param}'={tool_call.arguments[param]} "
                        f"exceeds maximum allowed {max_val}."
                    )
                    score = 0.0
            except (TypeError, ValueError):
                reasons.append(f"Invalid numeric value for '{param}'.")
                score = min(score, 0.2)

    passed = score >= 1.0 and not reasons
    explanation = (
        "Pre-Action RBAC, parameter schema, and policy limits passed."
        if passed
        else " ".join(reasons)
    )
    return VerifierResult(
        verifier_id="platform_pre_action_policy",
        mode="pre_action",
        score=score,
        passed=passed,
        explanation=explanation,
        weight=1.0,
        threshold=1.0,
    )


class OnlineGateMiddleware:
    """Production runtime quality gate middleware (Stage 1 blocking + Stage 2 async)."""

    def __init__(
        self,
        verifier_engine: VerifierEngine,
        trace_store: TraceStore,
        *,
        safe_fallback_message: str = SAFE_FALLBACK_MESSAGE,
    ) -> None:
        self.verifier_engine = verifier_engine
        self.trace_store = trace_store
        self.safe_fallback_message = safe_fallback_message
        self._background_tasks: set[asyncio.Task[Any]] = set()

    # ------------------------------------------------------------------
    # Hook 1: Pre-Action Gate (Tool-Call Interception)
    # ------------------------------------------------------------------

    async def check_pre_action(
        self,
        bundle: ExecutionBundle,
        tool_call: ToolCallRecord,
        agent_bundle: AgentBundle,
    ) -> PreActionDecision:
        """Intercept mutating or high-risk tool calls before execution."""
        # Read-only low-risk calls skip Pre-Action checks (Functional Spec Sec 3.B)
        if not tool_call.mutating and tool_call.risk_level == "low":
            return PreActionDecision(allowed=True, action="allow")

        bundle.pending_tool_call = tool_call
        det_result = _validate_tool_call_deterministic(tool_call, bundle, agent_bundle)

        eval_record = await self.verifier_engine.evaluate_stage(
            bundle,
            agent_bundle,
            modes=("pre_action",),
            stage="pre_action",
            enforce_blocking_timeout=True,
            extra_results=[det_result],
        )

        bundle.trajectory.append(
            TrajectoryStep(
                step_index=len(bundle.trajectory),
                kind="gate_check",
                content={
                    "hook": "pre_action",
                    "tool_name": tool_call.tool_name,
                    "passed": eval_record.passed_all_blocking,
                    "reward": eval_record.cumulative_reward,
                },
            )
        )

        if eval_record.passed_all_blocking:
            bundle.pending_tool_call = None
            return PreActionDecision(
                allowed=True,
                action="allow",
                eval_record=eval_record,
            )

        failed = [r for r in eval_record.results if not r.passed and not r.skipped]
        feedback = " | ".join(f"{r.verifier_id}: {r.explanation}" for r in failed)

        # High-risk mutating tools or RBAC violations escalate to Human-in-the-Loop (HITL)
        needs_hitl = tool_call.risk_level == "high" or any(
            "rbac violation" in r.explanation.lower() or "policy limit exceeded" in r.explanation.lower()
            for r in failed
        )

        tool_call.blocked = True
        tool_call.hitl_escalated = needs_hitl
        tool_call.error = feedback
        bundle.tool_calls.append(tool_call)
        bundle.pending_tool_call = None

        if needs_hitl:
            bundle.hitl_escalated = True
            self.trace_store.save_trace(bundle)
            self.trace_store.save_evaluation(eval_record)
            self._capture_regression_candidate(
                bundle,
                eval_record,
                trigger_reason="pre_action_hitl_escalation",
            )
            return PreActionDecision(
                allowed=False,
                action="hitl_escalate",
                feedback=feedback,
                eval_record=eval_record,
            )

        return PreActionDecision(
            allowed=False,
            action="self_correct",
            feedback=feedback,
            eval_record=eval_record,
        )

    # ------------------------------------------------------------------
    # Hook 2: Pre-Delivery Gate (Output Interception + Self-Correction)
    # ------------------------------------------------------------------

    async def execute_with_gates(
        self,
        *,
        task_input: str,
        agent_bundle: AgentBundle,
        run_agent: AgentTurnCallback,
        schedule_async_grading: bool = True,
    ) -> OnlineGateOutcome:
        """Run agent turn, enforce Hook 2 Pre-Delivery Gate + retries, then schedule Stage 2."""
        max_retries = agent_bundle.manifest.execution_profile.max_revision_retries
        feedback: str | None = None
        retries_used = 0
        bundle: ExecutionBundle | None = None
        pre_eval: EvaluationRecord | None = None

        for attempt in range(max_retries + 1):
            bundle = await run_agent(task_input, feedback, attempt)
            bundle.retry_count = attempt

            pre_eval = await self.verifier_engine.evaluate_stage(
                bundle,
                agent_bundle,
                modes=("pre_delivery",),
                stage="pre_delivery",
                enforce_blocking_timeout=True,
            )
            bundle.trajectory.append(
                TrajectoryStep(
                    step_index=len(bundle.trajectory),
                    kind="gate_check",
                    content={
                        "hook": "pre_delivery",
                        "attempt": attempt,
                        "passed": pre_eval.passed_all_blocking,
                        "reward": pre_eval.cumulative_reward,
                        "alerts": pre_eval.alerts,
                    },
                )
            )

            if pre_eval.passed_all_blocking:
                break

            failed = [r for r in pre_eval.results if not r.passed and not r.skipped]
            feedback = " ; ".join(f"[{r.verifier_id}] {r.explanation}" for r in failed)

            if attempt < max_retries:
                retries_used += 1
                bundle.trajectory.append(
                    TrajectoryStep(
                        step_index=len(bundle.trajectory),
                        kind="revision",
                        content={"attempt": attempt + 1, "verifier_feedback": feedback},
                    )
                )
            else:
                bundle.fallback_triggered = True
                bundle.output = self.safe_fallback_message

        assert bundle is not None and pre_eval is not None

        # Persist trace + pre-delivery verdict immediately (PII-redacted for production)
        self.trace_store.save_trace(bundle)
        self.trace_store.save_evaluation(pre_eval)

        if schedule_async_grading:
            task = asyncio.create_task(
                self.run_async_post_grading(bundle, agent_bundle, pre_eval)
            )
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

        return OnlineGateOutcome(
            bundle=bundle,
            pre_delivery_eval=pre_eval,
            delivered_output=bundle.output,
            fallback_triggered=bundle.fallback_triggered,
            retries_used=retries_used,
            async_eval_scheduled=schedule_async_grading,
        )

    # ------------------------------------------------------------------
    # Stage 2: Asynchronous Production Grading & Regression Capture
    # ------------------------------------------------------------------

    async def run_async_post_grading(
        self,
        bundle: ExecutionBundle,
        agent_bundle: AgentBundle,
        pre_delivery_eval: EvaluationRecord | None = None,
    ) -> EvaluationRecord:
        """Run non-blocking async_post verifiers, compute full reward, and harvest failures."""
        pre_results = list(pre_delivery_eval.results) if pre_delivery_eval else []
        full_eval = await self.verifier_engine.evaluate_stage(
            bundle,
            agent_bundle,
            modes=("async_post",),
            stage="async_post",
            enforce_blocking_timeout=False,
            extra_results=pre_results,
        )

        self.trace_store.save_evaluation(
            full_eval,
            bundle=bundle,
            calibration_sample_rate=agent_bundle.manifest.calibration_sample_rate,
        )

        reward_threshold = agent_bundle.manifest.regression_reward_threshold
        should_capture = (
            full_eval.cumulative_reward < reward_threshold
            or bundle.fallback_triggered
            or bundle.hitl_escalated
        )
        if should_capture:
            reasons = []
            if full_eval.cumulative_reward < reward_threshold:
                reasons.append(
                    f"cumulative_reward({full_eval.cumulative_reward:.3f})<{reward_threshold:.2f}"
                )
            if bundle.fallback_triggered:
                reasons.append("pre_delivery_fallback_triggered")
            if bundle.hitl_escalated:
                reasons.append("pre_action_hitl_escalated")
            self._capture_regression_candidate(
                bundle,
                full_eval,
                trigger_reason="; ".join(reasons),
            )

        return full_eval

    async def drain_background_tasks(self) -> None:
        """Await all in-flight Stage 2 async grading tasks (useful in tests & graceful shutdown)."""
        if self._background_tasks:
            await asyncio.gather(*list(self._background_tasks), return_exceptions=True)

    def _capture_regression_candidate(
        self,
        bundle: ExecutionBundle,
        eval_record: EvaluationRecord,
        *,
        trigger_reason: str,
    ) -> str:
        failure_tags = [
            f"failed:{r.verifier_id}"
            for r in eval_record.results
            if not r.skipped and not r.passed
        ]
        if bundle.fallback_triggered:
            failure_tags.append("fallback_triggered")
        if bundle.hitl_escalated:
            failure_tags.append("hitl_escalated")

        candidate = RegressionCandidate(
            trace_id=bundle.trace_id,
            agent_id=bundle.agent_id,
            agent_version=bundle.agent_version,
            task_input=bundle.task_input,
            user_context=bundle.user_context,
            trajectory=bundle.trajectory,
            output=bundle.output,
            final_env_state=bundle.final_env_state,
            domain_artifacts=bundle.domain_artifacts,
            cumulative_reward=eval_record.cumulative_reward,
            failure_tags=failure_tags,
            trigger_reason=trigger_reason,
        )
        return self.trace_store.enqueue_regression_candidate(candidate)
