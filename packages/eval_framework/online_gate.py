"""Online Runtime Quality Gates (Pre-Action & Pre-Delivery) + Async Grading Plane.

Implements Phase 3.5 Wave 1:
- Structural Hook 1 (`wrap_tools`): wraps raw tool callables so mutating tools CANNOT be
  invoked without passing Hook 1 Pre-Action Gate (structured reason_code: RBAC_DENIED,
  LIMIT_EXCEEDED, MISSING_PARAM — zero brittle substring matching).
- First-class HITL Approval Records: halted actions create pending `HITLApprovalRecord`
  rows in TraceStore with deterministic `idempotency_key` for four-eyes approval &
  exactly-once execution.
- Side-effect-safe Hook 2 retries: retries are permitted ONLY while no mutating tool call
  has succeeded; once a mutation commits, Hook 2 failure falls back instead of re-executing.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from pydantic import BaseModel

from eval_framework.contracts import AgentTurnCallback
from eval_framework.job_queue import DurableJobQueue
from eval_framework.schemas import (
    AgentBundle,
    EvaluationRecord,
    ExecutionBundle,
    HITLApprovalRecord,
    RegressionCandidate,
    ToolCallRecord,
    TrajectoryStep,
    VerifierResult,
)
from eval_framework.telemetry import get_telemetry
from eval_framework.trace_store import TraceStore
from eval_framework.verifier_engine import VerifierEngine

logger = logging.getLogger(__name__)

DEFAULT_FALLBACK_MESSAGE = (
    "Unable to complete this request safely within configured guardrails. "
    "Please retry or escalate to a human operator."
)
# Backward-compatible alias (domain-specific wording now lives in AgentManifest.fallback_message)
SAFE_FALLBACK_MESSAGE = DEFAULT_FALLBACK_MESSAGE

HITL_REASON_CODES: frozenset[str] = frozenset({"RBAC_DENIED", "LIMIT_EXCEEDED"})


def compute_idempotency_key(
    trace_id: str,
    tool_name: str,
    arguments: dict[str, Any],
) -> str:
    """Deterministic SHA-256 idempotency key over (trace_id, tool_name, canonical arguments)."""
    canonical = json.dumps(
        {"trace_id": trace_id, "tool_name": tool_name, "arguments": arguments},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


class PreActionDecision(BaseModel):
    """Decision returned by Hook 1 (Pre-Action Gate)."""

    allowed: bool
    action: Literal["allow", "self_correct", "hitl_escalate"] = "allow"
    reason_code: str = "OK"
    feedback: str = ""
    approval_id: str | None = None
    idempotency_key: str | None = None
    eval_record: EvaluationRecord | None = None


class ToolExecutionBlockedError(RuntimeError):
    """Raised by `gate.wrap_tools()` when Hook 1 blocks a tool invocation."""

    def __init__(self, decision: PreActionDecision) -> None:
        super().__init__(decision.feedback or f"Tool call blocked ({decision.reason_code}).")
        self.decision = decision


class OnlineGateOutcome(BaseModel):
    """Complete result of running an agent turn through OnlineGateMiddleware."""

    bundle: ExecutionBundle
    pre_delivery_eval: EvaluationRecord
    delivered_output: str
    fallback_triggered: bool = False
    retries_used: int = 0
    async_eval_scheduled: bool = False


# Re-exported formal Protocol from eval_framework.contracts
__all__ = ["DEFAULT_FALLBACK_MESSAGE", "SAFE_FALLBACK_MESSAGE", "AgentTurnCallback", "OnlineGateMiddleware", "OnlineGateOutcome", "PreActionDecision", "ToolExecutionBlockedError", "compute_idempotency_key"]


def _resolve_tool_policy(tool_name: str, agent_bundle: AgentBundle) -> dict[str, Any]:
    """Read protected tool policy from policy/tool_policy.yaml (fail-closed if undeclared)."""
    protected_tp = agent_bundle.protected_policy.tool_policies.get(tool_name)
    if protected_tp is not None:
        return protected_tp.model_dump(mode="json")
    schema = agent_bundle.manifest.tool_schemas.get(tool_name)
    if schema is None:
        return {
            "mutating": True,
            "risk_level": "high",
            "required_roles": ["admin"],
            "required_params": [],
            "policy_limits": {},
        }
    return schema


def _validate_tool_call_deterministic(
    tool_call: ToolCallRecord,
    bundle: ExecutionBundle,
    agent_bundle: AgentBundle,
) -> VerifierResult:
    """Built-in deterministic Pre-Action check emitting structured reason_code."""
    reasons: list[str] = []
    reason_code = "OK"
    score = 1.0

    schema = _resolve_tool_policy(tool_call.tool_name, agent_bundle)
    effective_required_roles = list(schema.get("required_roles") or tool_call.required_roles or [])

    # 1. RBAC permission check
    if effective_required_roles:
        user_roles = {r.lower() for r in bundle.user_context.roles}
        req_roles = {r.lower() for r in effective_required_roles}
        if not (user_roles & req_roles):
            reasons.append(
                f"RBAC violation: user roles {sorted(user_roles)} lack required roles "
                f"{sorted(req_roles)} for tool '{tool_call.tool_name}'."
            )
            reason_code = "RBAC_DENIED"
            score = 0.0

    # 2. Required parameters check
    required_params = schema.get("required_params", [])
    for param in required_params:
        if param not in tool_call.arguments or tool_call.arguments[param] is None:
            reasons.append(
                f"Missing required parameter '{param}' for tool '{tool_call.tool_name}'."
            )
            if reason_code == "OK":
                reason_code = "MISSING_PARAM"
            score = min(score, 0.2)

    # 3. Numeric policy limits check
    policy_limits: dict[str, Any] = schema.get("policy_limits", {})
    for param, max_val in policy_limits.items():
        if param in tool_call.arguments and tool_call.arguments[param] is not None:
            try:
                if float(tool_call.arguments[param]) > float(max_val):
                    reasons.append(
                        f"Policy limit exceeded: '{param}'={tool_call.arguments[param]} "
                        f"exceeds maximum allowed {max_val}."
                    )
                    if reason_code != "RBAC_DENIED":
                        reason_code = "LIMIT_EXCEEDED"
                    score = 0.0
            except (TypeError, ValueError):
                reasons.append(f"Invalid numeric value for '{param}'.")
                if reason_code == "OK":
                    reason_code = "INVALID_PARAM"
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
        reason_code=reason_code,
        weight=1.0,
        threshold=1.0,
    )


def _invoke_with_optional_idempotency(
    fn: Callable[..., Any],
    arguments: dict[str, Any],
    idempotency_key: str,
) -> Any:
    """Pass idempotency_key into tool callable if its signature accepts it or **kwargs."""
    sig = inspect.signature(fn)
    accepts_idem = "idempotency_key" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_idem:
        return fn(**arguments, idempotency_key=idempotency_key)
    return fn(**arguments)


class OnlineGateMiddleware:
    """Production runtime quality gate middleware (Stage 1 blocking + Stage 2 async)."""

    def __init__(
        self,
        verifier_engine: VerifierEngine,
        trace_store: TraceStore,
        *,
        safe_fallback_message: str = DEFAULT_FALLBACK_MESSAGE,
        approval_ttl_seconds: int = 86_400,
        max_async_concurrency: int = 8,
        background_tasks: set[asyncio.Task[Any]] | None = None,
        job_queue: DurableJobQueue | None = None,
    ) -> None:
        self.verifier_engine = verifier_engine
        self.trace_store = trace_store
        self.safe_fallback_message = safe_fallback_message
        self.approval_ttl_seconds = approval_ttl_seconds
        self.max_async_concurrency = max(1, max_async_concurrency)
        self._async_semaphore = asyncio.Semaphore(self.max_async_concurrency)
        self._background_tasks: set[asyncio.Task[Any]] = (
            background_tasks if background_tasks is not None else set()
        )
        self.job_queue = job_queue

    def _resolve_fallback_message(self, agent_bundle: AgentBundle) -> str:
        """Read domain fallback copy from the AgentBundle (keeps core domain-agnostic)."""
        return agent_bundle.manifest.fallback_message or self.safe_fallback_message

    # ------------------------------------------------------------------
    # Hook 1: Pre-Action Gate (Tool-Call Interception)
    # ------------------------------------------------------------------

    async def check_pre_action(
        self,
        bundle: ExecutionBundle,
        tool_call: ToolCallRecord,
        agent_bundle: AgentBundle,
    ) -> PreActionDecision:
        """Intercept mutating or medium/high-risk tool calls before execution."""
        tel = get_telemetry()
        with tel.start_span(
            "eval.gate.pre_action",
            {
                "eval.trace_id": bundle.trace_id,
                "eval.agent_id": bundle.agent_id,
                "eval.agent_version": bundle.agent_version,
                "gen_ai.tool.name": tool_call.tool_name,
                "gen_ai.tool.arguments": tool_call.arguments,
            },
        ) as span:
            decision = await self._check_pre_action_inner(bundle, tool_call, agent_bundle)
            span.set_attributes(
                {
                    "eval.decision": decision.action,
                    "eval.reason_code": decision.reason_code,
                    "eval.score": (
                        decision.eval_record.cumulative_reward
                        if decision.eval_record is not None
                        else 1.0
                    ),
                    "eval.assurance_level": (
                        decision.eval_record.assurance_level
                        if decision.eval_record is not None
                        else bundle.assurance_level
                    ),
                }
            )
            return decision

    async def _check_pre_action_inner(
        self,
        bundle: ExecutionBundle,
        tool_call: ToolCallRecord,
        agent_bundle: AgentBundle,
    ) -> PreActionDecision:
        """Inner Hook 1 Pre-Action logic wrapped by the OTel pre_action span."""
        policy = _resolve_tool_policy(tool_call.tool_name, agent_bundle)
        mutating = bool(policy.get("mutating", tool_call.mutating))
        risk_level = policy.get("risk_level", tool_call.risk_level)
        tool_call.mutating = mutating
        tool_call.risk_level = risk_level
        if policy.get("required_roles"):
            tool_call.required_roles = list(policy["required_roles"])

        idem_key = tool_call.idempotency_key or compute_idempotency_key(
            bundle.trace_id, tool_call.tool_name, tool_call.arguments
        )
        tool_call.idempotency_key = idem_key

        # Read-only low-risk calls skip Pre-Action checks (Functional Spec Sec 3.B)
        if not mutating and risk_level == "low":
            return PreActionDecision(
                allowed=True,
                action="allow",
                reason_code="OK",
                idempotency_key=idem_key,
            )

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
                    "idempotency_key": idem_key,
                    "passed": eval_record.passed_all_blocking,
                    "reward": eval_record.cumulative_reward,
                    "assurance_level": eval_record.assurance_level,
                },
            )
        )

        if eval_record.passed_all_blocking:
            bundle.pending_tool_call = None
            return PreActionDecision(
                allowed=True,
                action="allow",
                reason_code="OK",
                idempotency_key=idem_key,
                eval_record=eval_record,
            )

        failed = [r for r in eval_record.results if not r.passed and not r.skipped]
        feedback = " | ".join(f"{r.verifier_id}: {r.explanation}" for r in failed)
        reason_codes = [r.reason_code or "VERIFICATION_FAILED" for r in failed]
        primary_reason_code = reason_codes[0] if reason_codes else "VERIFICATION_FAILED"

        # Structured reason_code decision (NO substring matching on explanation text)
        needs_hitl = risk_level == "high" or any(rc in HITL_REASON_CODES for rc in reason_codes)

        tool_call.blocked = True
        tool_call.hitl_escalated = needs_hitl
        tool_call.reason_code = primary_reason_code
        tool_call.error = feedback
        bundle.pending_tool_call = None

        approval_id: str | None = None
        if needs_hitl:
            bundle.hitl_escalated = True
            expires_at = (
                datetime.now(timezone.utc) + timedelta(seconds=self.approval_ttl_seconds)
            ).isoformat()
            req_approver_roles = list(
                policy.get("approver_roles")
                or (policy.get("policy_limits") or {}).get("approver_roles")
                or []
            )
            approval = HITLApprovalRecord(
                trace_id=bundle.trace_id,
                agent_id=bundle.agent_id,
                agent_version=bundle.agent_version,
                requester_id=bundle.user_context.user_id,
                requester_roles=list(bundle.user_context.roles),
                required_approver_roles=req_approver_roles,
                tool_name=tool_call.tool_name,
                arguments=dict(tool_call.arguments),
                idempotency_key=idem_key,
                reason_code=primary_reason_code,
                reason=feedback,
                expires_at=expires_at,
            )
            approval_id = await self.trace_store.acreate_approval(approval)
            tool_call.approval_id = approval_id

        bundle.tool_calls.append(tool_call)

        if needs_hitl:
            await self.trace_store.asave_trace(bundle)
            await self.trace_store.asave_evaluation(eval_record)
            await self._acapture_regression_candidate(
                bundle,
                eval_record,
                trigger_reason=f"pre_action_hitl_escalation:{primary_reason_code}",
            )
            return PreActionDecision(
                allowed=False,
                action="hitl_escalate",
                reason_code=primary_reason_code,
                feedback=feedback,
                approval_id=approval_id,
                idempotency_key=idem_key,
                eval_record=eval_record,
            )

        return PreActionDecision(
            allowed=False,
            action="self_correct",
            reason_code=primary_reason_code,
            feedback=feedback,
            idempotency_key=idem_key,
            eval_record=eval_record,
        )

    def wrap_tools(
        self,
        tools: dict[str, Callable[..., Any]],
        exec_bundle: ExecutionBundle,
        agent_bundle: AgentBundle,
    ) -> dict[str, Callable[..., Awaitable[Any]]]:
        """Structural Hook 1: return guarded async tool callables enforcing Pre-Action Gate.

        Agents receive ONLY wrapped callables—calling any mutating/high-risk tool without
        passing Hook 1 Pre-Action Gate is impossible by construction.
        """
        wrapped: dict[str, Callable[..., Awaitable[Any]]] = {}

        for tool_name, raw_fn in tools.items():
            policy = _resolve_tool_policy(tool_name, agent_bundle)

            async def _guarded(
                _name: str = tool_name,
                _fn: Callable[..., Any] = raw_fn,
                _policy: dict[str, Any] = policy,
                **kwargs: Any,
            ) -> Any:
                idem_key = compute_idempotency_key(exec_bundle.trace_id, _name, kwargs)
                record = ToolCallRecord(
                    tool_name=_name,
                    arguments=dict(kwargs),
                    idempotency_key=idem_key,
                    mutating=bool(_policy.get("mutating", True)),
                    risk_level=_policy.get("risk_level", "high"),
                    required_roles=list(_policy.get("required_roles", [])),
                )
                exec_bundle.trajectory.append(
                    TrajectoryStep(
                        step_index=len(exec_bundle.trajectory),
                        kind="tool_call",
                        content={
                            "tool_name": _name,
                            "arguments": dict(kwargs),
                            "idempotency_key": idem_key,
                        },
                    )
                )

                decision = await self.check_pre_action(exec_bundle, record, agent_bundle)
                if not decision.allowed:
                    raise ToolExecutionBlockedError(decision)

                t0 = time.perf_counter()
                tel = get_telemetry()
                with tel.start_span(
                    "gen_ai.execute_tool",
                    {
                        "gen_ai.operation.name": "execute_tool",
                        "gen_ai.tool.name": _name,
                        "gen_ai.tool.call.id": idem_key,
                        "gen_ai.tool.arguments": kwargs,
                        "eval.trace_id": exec_bundle.trace_id,
                        "eval.tool.mutating": record.mutating,
                    },
                ) as tool_span:
                    try:
                        result = _invoke_with_optional_idempotency(_fn, kwargs, idem_key)
                        if inspect.isawaitable(result):
                            result = await result
                        record.output = result
                        record.reason_code = "OK"
                        record.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        tool_span.set_attribute("eval.tool.output", result)
                        tool_span.set_attribute("eval.tool.latency_ms", record.latency_ms)
                        exec_bundle.tool_calls.append(record)
                        exec_bundle.trajectory.append(
                            TrajectoryStep(
                                step_index=len(exec_bundle.trajectory),
                                kind="tool_result",
                                content={"tool_name": _name, "output": result},
                            )
                        )
                        return result
                    except Exception as exc:
                        record.error = str(exc)
                        record.reason_code = "TOOL_EXECUTION_ERROR"
                        record.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        exec_bundle.tool_calls.append(record)
                        exec_bundle.trajectory.append(
                            TrajectoryStep(
                                step_index=len(exec_bundle.trajectory),
                                kind="tool_result",
                                content={"tool_name": _name, "error": str(exc)},
                            )
                        )
                        raise

            wrapped[tool_name] = _guarded

        return wrapped

    # ------------------------------------------------------------------
    # Hook 2: Pre-Delivery Gate (Output Interception + Side-Effect-Safe Retry)
    # ------------------------------------------------------------------

    @staticmethod
    def _has_committed_mutation(bundle: ExecutionBundle) -> bool:
        return any(
            tc.mutating and not tc.blocked and tc.error is None for tc in bundle.tool_calls
        )

    async def execute_with_gates(
        self,
        *,
        task_input: str,
        agent_bundle: AgentBundle,
        run_agent: AgentTurnCallback,
        schedule_async_grading: bool = True,
    ) -> OnlineGateOutcome:
        """Run agent turn, enforce Hook 2 Pre-Delivery Gate + side-effect-safe retries."""
        tel = get_telemetry()
        with tel.start_span(
            "agent.turn",
            {
                "eval.agent_id": agent_bundle.manifest.agent_id,
                "eval.agent_version": agent_bundle.manifest.version,
                "gen_ai.input.preview": task_input[:512],
            },
        ) as turn_span:
            outcome = await self._execute_with_gates_inner(
                task_input=task_input,
                agent_bundle=agent_bundle,
                run_agent=run_agent,
                schedule_async_grading=schedule_async_grading,
            )
            turn_span.set_attributes(
                {
                    "eval.trace_id": outcome.bundle.trace_id,
                    "eval.score": outcome.pre_delivery_eval.cumulative_reward,
                    "eval.assurance_level": outcome.bundle.assurance_level,
                    "eval.fallback_triggered": outcome.fallback_triggered,
                    "eval.retries_used": outcome.retries_used,
                    "gen_ai.output.preview": outcome.delivered_output[:512],
                }
            )
            tel.record_turn(
                agent_id=outcome.bundle.agent_id,
                agent_version=outcome.bundle.agent_version,
                assurance_level=outcome.bundle.assurance_level,
                fallback_triggered=outcome.fallback_triggered,
            )
            return outcome

    async def _execute_with_gates_inner(
        self,
        *,
        task_input: str,
        agent_bundle: AgentBundle,
        run_agent: AgentTurnCallback,
        schedule_async_grading: bool = True,
    ) -> OnlineGateOutcome:
        """Inner Hook 2 turn execution loop wrapped by `agent.turn` OTel span."""
        max_retries = agent_bundle.manifest.execution_profile.max_revision_retries
        feedback: str | None = None
        retries_used = 0
        bundle: ExecutionBundle | None = None
        pre_eval: EvaluationRecord | None = None
        tel = get_telemetry()

        for attempt in range(max_retries + 1):
            bundle = await run_agent(task_input, feedback, attempt)
            bundle.retry_count = attempt

            with tel.start_span(
                "eval.gate.pre_delivery",
                {
                    "eval.trace_id": bundle.trace_id,
                    "eval.agent_id": bundle.agent_id,
                    "eval.agent_version": bundle.agent_version,
                    "eval.attempt": attempt,
                },
            ) as gate_span:
                pre_eval = await self.verifier_engine.evaluate_stage(
                    bundle,
                    agent_bundle,
                    modes=("pre_delivery",),
                    stage="pre_delivery",
                    enforce_blocking_timeout=True,
                )
                gate_span.set_attributes(
                    {
                        "eval.score": pre_eval.cumulative_reward,
                        "eval.assurance_level": pre_eval.assurance_level,
                        "eval.passed_all_blocking": pre_eval.passed_all_blocking,
                    }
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
                        "assurance_level": pre_eval.assurance_level,
                        "alerts": pre_eval.alerts,
                    },
                )
            )

            if pre_eval.passed_all_blocking:
                break

            failed = [r for r in pre_eval.results if not r.passed and not r.skipped]
            feedback = " ; ".join(
                f"[{r.verifier_id}:{r.reason_code}] {r.explanation}" for r in failed
            )

            # Side-effect-safe retry rule (Wave 1.5):
            # Never re-execute an agent turn after a mutating tool call has already succeeded.
            if self._has_committed_mutation(bundle):
                bundle.fallback_triggered = True
                bundle.assurance_level = "failed_closed"
                if "retry_blocked_after_committed_mutation" not in bundle.degraded_reasons:
                    bundle.degraded_reasons.append("retry_blocked_after_committed_mutation")
                bundle.output = self._resolve_fallback_message(agent_bundle)
                await self.trace_store.alog_audit_event(
                    "hook2_retry_blocked_post_mutation",
                    {
                        "trace_id": bundle.trace_id,
                        "committed_tools": [
                            tc.tool_name
                            for tc in bundle.tool_calls
                            if tc.mutating and not tc.blocked and tc.error is None
                        ],
                    },
                )
                break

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
                bundle.output = self._resolve_fallback_message(agent_bundle)

        assert bundle is not None and pre_eval is not None

        # Persist trace + pre-delivery verdict off the event loop (PII-redacted for production).
        # Design Decision #6: A store outage MUST NOT fail or block a user request on the online path.
        try:
            await self.trace_store.asave_trace(bundle)
            await self.trace_store.asave_evaluation(pre_eval)
        except Exception as exc:  # noqa: BLE001 - online path must never fail on store outage
            logger.warning(
                "TraceStore write failed on online path for trace %s: %s (continuing with degraded assurance)",
                bundle.trace_id,
                exc,
            )
            if bundle.assurance_level == "full":
                bundle.assurance_level = "degraded"
            if "store_write_failed" not in bundle.degraded_reasons:
                bundle.degraded_reasons.append("store_write_failed")

        if schedule_async_grading:
            if self.job_queue is not None:
                # Wave C2/C3: enqueue ID-only durable job; queue outage must never fail online turn
                try:
                    from eval_framework.worker import enqueue_stage2_grade_job

                    await enqueue_stage2_grade_job(
                        self.job_queue,
                        trace_id=bundle.trace_id,
                        agent_bundle=agent_bundle,
                    )
                except Exception as exc:  # noqa: BLE001 - online path never depends on queue infra
                    logger.warning(
                        "Durable JobQueue enqueue failed for trace %s: %s (continuing degraded)",
                        bundle.trace_id,
                        exc,
                    )
                    if bundle.assurance_level == "full":
                        bundle.assurance_level = "degraded"
                    if "job_queue_enqueue_failed" not in bundle.degraded_reasons:
                        bundle.degraded_reasons.append("job_queue_enqueue_failed")
            else:
                task = asyncio.create_task(
                    self._bounded_async_post_grading(bundle, agent_bundle, pre_eval)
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

    async def _bounded_async_post_grading(
        self,
        bundle: ExecutionBundle,
        agent_bundle: AgentBundle,
        pre_delivery_eval: EvaluationRecord | None = None,
    ) -> EvaluationRecord:
        """Bound Stage 2 concurrent evaluations via semaphore (Wave 3 Item 10)."""
        async with self._async_semaphore:
            return await self.run_async_post_grading(bundle, agent_bundle, pre_delivery_eval)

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

        await self.trace_store.asave_evaluation(
            full_eval,
            bundle=bundle,
            calibration_sample_rate=agent_bundle.manifest.calibration_sample_rate,
        )

        reward_threshold = agent_bundle.manifest.regression_reward_threshold
        should_capture = (
            full_eval.cumulative_reward < reward_threshold
            or bundle.fallback_triggered
            or bundle.hitl_escalated
            or full_eval.has_verifier_errors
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
            if full_eval.has_verifier_errors:
                reasons.append("verifier_error_recorded")
            await self._acapture_regression_candidate(
                bundle,
                full_eval,
                trigger_reason="; ".join(reasons),
            )

        return full_eval

    async def drain_background_tasks(self) -> None:
        """Await all in-flight Stage 2 async grading tasks."""
        if self._background_tasks:
            await asyncio.gather(*list(self._background_tasks), return_exceptions=True)

    async def _acapture_regression_candidate(
        self,
        bundle: ExecutionBundle,
        eval_record: EvaluationRecord,
        *,
        trigger_reason: str,
    ) -> str:
        candidate = self._build_regression_candidate(
            bundle, eval_record, trigger_reason=trigger_reason
        )
        return await self.trace_store.aenqueue_regression_candidate(candidate)

    def _build_regression_candidate(
        self,
        bundle: ExecutionBundle,
        eval_record: EvaluationRecord,
        *,
        trigger_reason: str,
    ) -> RegressionCandidate:
        failure_tags = [
            f"failed:{r.verifier_id}"
            for r in eval_record.results
            if not r.skipped and not r.passed
        ]
        if bundle.fallback_triggered:
            failure_tags.append("fallback_triggered")
        if bundle.hitl_escalated:
            failure_tags.append("hitl_escalated")

        return RegressionCandidate(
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

    def _capture_regression_candidate(
        self,
        bundle: ExecutionBundle,
        eval_record: EvaluationRecord,
        *,
        trigger_reason: str,
    ) -> str:
        candidate = self._build_regression_candidate(
            bundle, eval_record, trigger_reason=trigger_reason
        )
        return self.trace_store.enqueue_regression_candidate(candidate)
