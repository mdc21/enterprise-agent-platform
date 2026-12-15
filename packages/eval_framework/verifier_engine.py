"""Async Verifier Engine with fail-closed semantics, degraded-assurance tracking, and reward math.

Implements Phase 3.5 Wave 1:
- Verifier contract: should_run(bundle) -> bool, evaluate(bundle, spec) -> VerifierResult
- Fail-closed by default: errors/timeouts are NOT silently skipped unless explicitly
  configured (`on_error` / `on_timeout` = `degrade` | `fail_open`) on non-pre-action checks
- Pre-Action verifiers are ALWAYS fail-closed regardless of YAML configuration
- Any degraded path visibly marks `assurance_level="degraded"` + `degraded_reasons` on trace & eval
- Weighted cumulative reward: Reward = Sum(Wi * Si) / Sum(Wi) over active verifiers
- Cross-Model Isolation enforcement between generator and LLM-as-a-judge verifiers
"""

from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from typing import Literal

from eval_framework.llm_gateway import CircuitOpenError, assert_cross_model_isolation
from eval_framework.provenance import (
    compute_judge_prompt_hash,
    get_git_sha,
    get_judge_models,
)
from eval_framework.rate_limiter import JudgeConcurrencyLimiter
from eval_framework.schemas import (
    AgentBundle,
    AssuranceLevel,
    EvaluationRecord,
    ExecutionBundle,
    FailMode,
    VerifierKind,
    VerifierMode,
    VerifierResult,
    VerifierSpec,
)
from eval_framework.telemetry import get_telemetry
from eval_framework.trace_store import TraceStore

logger = logging.getLogger(__name__)


class Verifier(ABC):
    """Base contract for every deterministic or LLM-based verifier (Tech Spec Sec 3.B)."""

    verifier_id: str
    kind: VerifierKind = "deterministic"

    def should_run(self, bundle: ExecutionBundle) -> bool:
        """Evaluate activation condition before running (or spending LLM tokens)."""
        return True

    @abstractmethod
    async def evaluate(
        self,
        bundle: ExecutionBundle,
        spec: VerifierSpec,
    ) -> VerifierResult:
        """Grade the ExecutionBundle and return a normalized [0.0, 1.0] VerifierResult."""


class VerifierRegistry:
    """Registry mapping verifier_id -> Verifier instance (domain-agnostic)."""

    def __init__(self) -> None:
        self._verifiers: dict[str, Verifier] = {}

    def register(self, verifier: Verifier) -> None:
        self._verifiers[verifier.verifier_id] = verifier

    def get(self, verifier_id: str) -> Verifier | None:
        return self._verifiers.get(verifier_id)

    def list_ids(self) -> list[str]:
        return sorted(self._verifiers.keys())


def compute_cumulative_reward(results: list[VerifierResult]) -> tuple[float, float]:
    """Compute normalized weighted average over active verifiers.

    - Conditionally skipped verifiers (`skipped=True` and not `errored`) are excluded.
    - Explicitly degraded/fail-open timed-out verifiers (`skipped=True`) are excluded.
    - Not-evaluatable verifiers (`not_evaluatable=True`, missing artifacts) are excluded.
    - Fail-closed errored verifiers (`skipped=False, errored=True`) stay in the denominator at 0.0.
    """
    active = [
        r for r in results if not r.skipped and not r.not_evaluatable and r.weight > 0.0
    ]
    weight_sum = sum(r.weight for r in active)
    if weight_sum <= 0.0:
        return 1.0, 0.0
    weighted_sum = sum(r.weight * r.score for r in active)
    reward = max(0.0, min(1.0, weighted_sum / weight_sum))
    return round(reward, 6), round(weight_sum, 6)


class VerifierEngine:
    """Executes verifiers concurrently with fail-closed defaults, activation checks, and reward math."""

    def __init__(
        self,
        registry: VerifierRegistry,
        *,
        trace_store: TraceStore | None = None,
        judge_limiter: JudgeConcurrencyLimiter | None = None,
    ) -> None:
        self.registry = registry
        self.trace_store = trace_store
        self.judge_limiter = judge_limiter or JudgeConcurrencyLimiter()

    def validate_cross_model_isolation(self, agent_bundle: AgentBundle) -> None:
        """Verify LLM judge models belong to a different model family than the generator."""
        routing = agent_bundle.manifest.model_routing
        if not routing.enforce_cross_model_isolation:
            return
        has_fast_llm = any(v.enabled and v.kind == "fast_llm" for v in agent_bundle.verifiers)
        has_cross_llm = any(
            v.enabled and v.kind == "cross_model_llm" for v in agent_bundle.verifiers
        )
        if has_fast_llm:
            assert_cross_model_isolation(
                routing.generator_model,
                routing.fast_judge_model,
                enforce=True,
            )
        if has_cross_llm:
            assert_cross_model_isolation(
                routing.generator_model,
                routing.cross_model_judge_model,
                enforce=True,
            )

    def _effective_fail_mode(self, spec: VerifierSpec, configured: FailMode) -> FailMode:
        # Pre-Action verifiers are ALWAYS fail-closed regardless of YAML config
        if spec.mode == "pre_action":
            return "fail_closed"
        return configured

    async def _run_one(
        self,
        verifier: Verifier,
        spec: VerifierSpec,
        bundle: ExecutionBundle,
        timeout_seconds: float | None,
    ) -> tuple[VerifierResult, list[str], list[str]]:
        """Execute a single verifier, returning (result, alerts, degraded_reasons)."""
        alerts: list[str] = []
        degraded_reasons: list[str] = []

        if spec.requires_artifacts:
            missing_arts = [
                art
                for art in spec.requires_artifacts
                if art not in bundle.domain_artifacts
                or bundle.domain_artifacts.get(art) in (None, [], {})
            ]
            if missing_arts:
                reason = (
                    f"not_evaluatable: missing required domain_artifacts {missing_arts}."
                )
                alerts.append(f"not_evaluatable:{spec.verifier_id}")
                return (
                    VerifierResult(
                        verifier_id=spec.verifier_id,
                        mode=spec.mode,
                        score=0.0,
                        passed=False,
                        explanation=reason,
                        reason_code="NOT_EVALUATABLE_MISSING_ARTIFACTS",
                        latency_ms=0.0,
                        skipped=False,
                        errored=False,
                        not_evaluatable=True,
                        weight=spec.weight,
                        threshold=spec.threshold,
                    ),
                    alerts,
                    degraded_reasons,
                )

        if not verifier.should_run(bundle):
            return (
                VerifierResult(
                    verifier_id=spec.verifier_id,
                    mode=spec.mode,
                    score=1.0,
                    passed=True,
                    explanation="Skipped: activation condition not met.",
                    reason_code="OK",
                    latency_ms=0.0,
                    skipped=True,
                    weight=spec.weight,
                    threshold=spec.threshold,
                ),
                alerts,
                degraded_reasons,
            )

        t0 = time.perf_counter()
        tel = get_telemetry()
        with tel.start_span(
            f"eval.verifier.{spec.verifier_id}",
            {
                "eval.trace_id": bundle.trace_id,
                "eval.verifier_id": spec.verifier_id,
                "eval.verifier_mode": spec.mode,
                "eval.verifier_kind": spec.kind,
            },
        ) as v_span:
            try:
                if spec.kind != "deterministic":
                    async with self.judge_limiter.slot():
                        coro = verifier.evaluate(bundle, spec)
                        if timeout_seconds is not None:
                            result = await asyncio.wait_for(coro, timeout=timeout_seconds)
                        else:
                            result = await coro
                else:
                    result = await verifier.evaluate(bundle, spec)

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                score = max(0.0, min(1.0, float(result.score)))
                passed = bool(result.passed and score >= spec.threshold)
                reason_code = result.reason_code or ("OK" if passed else "VERIFICATION_FAILED")
                normalized = result.model_copy(
                    update={
                        "mode": spec.mode,
                        "score": round(score, 4),
                        "passed": passed,
                        "reason_code": reason_code,
                        "weight": spec.weight,
                        "threshold": spec.threshold,
                        "latency_ms": round(result.latency_ms or elapsed_ms, 2),
                    }
                )
                v_span.set_attributes(
                    {
                        "eval.score": normalized.score,
                        "eval.passed": normalized.passed,
                        "eval.errored": False,
                        "eval.assurance_level": "full",
                        "eval.reason_code": normalized.reason_code,
                        "eval.explanation": normalized.explanation,
                    }
                )
                tel.record_verifier(
                    verifier_id=spec.verifier_id,
                    mode=spec.mode,
                    passed=normalized.passed,
                    errored=False,
                    reason_code=normalized.reason_code,
                )
                return normalized, alerts, degraded_reasons

            except asyncio.TimeoutError:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                fail_mode = self._effective_fail_mode(spec, spec.on_timeout)
                alert = f"verifier_timeout:{spec.verifier_id}"
                alerts.append(alert)

                if self.trace_store is not None:
                    self.trace_store.log_audit_event(
                        "verifier_timeout",
                        {
                            "trace_id": bundle.trace_id,
                            "verifier_id": spec.verifier_id,
                            "fail_mode": fail_mode,
                            "timeout_ms": round((timeout_seconds or 0.0) * 1000.0, 1),
                            "elapsed_ms": round(elapsed_ms, 2),
                        },
                    )

                tel.record_verifier(
                    verifier_id=spec.verifier_id,
                    mode=spec.mode,
                    passed=(fail_mode != "fail_closed"),
                    errored=True,
                    reason_code="VERIFIER_TIMEOUT",
                )

                if fail_mode == "fail_closed":
                    v_span.set_attributes(
                        {
                            "eval.score": 0.0,
                            "eval.passed": False,
                            "eval.errored": True,
                            "eval.assurance_level": "failed_closed",
                            "eval.reason_code": "VERIFIER_TIMEOUT",
                        }
                    )
                    logger.warning(
                        "Verifier %s timed out after %.1fms (fail_closed).",
                        spec.verifier_id,
                        elapsed_ms,
                    )
                    return (
                        VerifierResult(
                            verifier_id=spec.verifier_id,
                            mode=spec.mode,
                            score=0.0,
                            passed=False,
                            explanation=(
                                f"verifier_timeout (fail_closed): exceeded "
                                f"{int((timeout_seconds or 0) * 1000)}ms budget."
                            ),
                            reason_code="VERIFIER_TIMEOUT",
                            latency_ms=round(elapsed_ms, 2),
                            skipped=False,
                            timed_out=True,
                            errored=True,
                            weight=spec.weight,
                            threshold=spec.threshold,
                        ),
                        alerts,
                        degraded_reasons,
                    )

                # Explicit degrade or fail_open path: visibly record degraded assurance
                degraded_reasons.append(f"verifier_timeout:{spec.verifier_id}:{fail_mode}")
                v_span.set_attributes(
                    {
                        "eval.score": 0.0,
                        "eval.passed": True,
                        "eval.errored": True,
                        "eval.assurance_level": "degraded",
                        "eval.reason_code": "VERIFIER_TIMEOUT",
                    }
                )
                logger.warning(
                    "Verifier %s timed out after %.1fms (%s); recording degraded assurance.",
                    spec.verifier_id,
                    elapsed_ms,
                    fail_mode,
                )
                return (
                    VerifierResult(
                        verifier_id=spec.verifier_id,
                        mode=spec.mode,
                        score=0.0,
                        passed=True,
                        explanation=(
                            f"verifier_timeout ({fail_mode}): exceeded "
                            f"{int((timeout_seconds or 0) * 1000)}ms budget; fell back to deterministic checks."
                        ),
                        reason_code="VERIFIER_TIMEOUT",
                        latency_ms=round(elapsed_ms, 2),
                        skipped=True,
                        timed_out=True,
                        errored=False,
                        weight=spec.weight,
                        threshold=spec.threshold,
                    ),
                    alerts,
                    degraded_reasons,
                )

            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                fail_mode = self._effective_fail_mode(spec, spec.on_error)
                is_circuit = isinstance(exc, CircuitOpenError)
                reason_code = "CIRCUIT_OPEN" if is_circuit else "VERIFIER_ERROR"
                alert = f"{'circuit_open' if is_circuit else 'verifier_error'}:{spec.verifier_id}"
                alerts.append(alert)
                logger.exception(
                    "Verifier %s raised an unexpected error (%s)", spec.verifier_id, fail_mode
                )

                if self.trace_store is not None:
                    self.trace_store.log_audit_event(
                        "verifier_error",
                        {
                            "trace_id": bundle.trace_id,
                            "verifier_id": spec.verifier_id,
                            "fail_mode": fail_mode,
                            "reason_code": reason_code,
                            "error": str(exc),
                        },
                    )

                tel.record_verifier(
                    verifier_id=spec.verifier_id,
                    mode=spec.mode,
                    passed=(fail_mode != "fail_closed"),
                    errored=True,
                    reason_code=reason_code,
                )

                if fail_mode == "fail_closed":
                    v_span.set_attributes(
                        {
                            "eval.score": 0.0,
                            "eval.passed": False,
                            "eval.errored": True,
                            "eval.assurance_level": "failed_closed",
                            "eval.reason_code": reason_code,
                        }
                    )
                    return (
                        VerifierResult(
                            verifier_id=spec.verifier_id,
                            mode=spec.mode,
                            score=0.0,
                            passed=False,
                            explanation=f"Verifier error ({type(exc).__name__}, fail_closed): {exc}",
                            reason_code=reason_code,
                            latency_ms=round(elapsed_ms, 2),
                            skipped=False,
                            errored=True,
                            weight=spec.weight,
                            threshold=spec.threshold,
                        ),
                        alerts,
                        degraded_reasons,
                    )

                degraded_reasons.append(f"{reason_code.lower()}:{spec.verifier_id}:{fail_mode}")
                v_span.set_attributes(
                    {
                        "eval.score": 0.0,
                        "eval.passed": True,
                        "eval.errored": True,
                        "eval.assurance_level": "degraded",
                        "eval.reason_code": reason_code,
                    }
                )
                return (
                    VerifierResult(
                        verifier_id=spec.verifier_id,
                        mode=spec.mode,
                        score=0.0,
                        passed=True,
                        explanation=f"Verifier error ({type(exc).__name__}, {fail_mode}): {exc}",
                        reason_code=reason_code,
                        latency_ms=round(elapsed_ms, 2),
                        skipped=True,
                        errored=True,
                        weight=spec.weight,
                        threshold=spec.threshold,
                    ),
                    alerts,
                    degraded_reasons,
                )

    async def evaluate_stage(
        self,
        bundle: ExecutionBundle,
        agent_bundle: AgentBundle,
        *,
        modes: tuple[VerifierMode, ...],
        stage: Literal["pre_action", "pre_delivery", "async_post", "offline_full"],
        enforce_blocking_timeout: bool = False,
        extra_results: list[VerifierResult] | None = None,
    ) -> EvaluationRecord:
        """Run all enabled verifiers matching `modes` in parallel and compute reward."""
        self.validate_cross_model_isolation(agent_bundle)

        selected_specs = [
            spec for spec in agent_bundle.verifiers if spec.enabled and spec.mode in modes
        ]
        timeout_s = (
            agent_bundle.manifest.execution_profile.blocking_timeout_ms / 1000.0
            if enforce_blocking_timeout
            else None
        )

        tasks = []
        missing_alerts: list[str] = []
        for spec in selected_specs:
            verifier = self.registry.get(spec.verifier_id)
            if verifier is None:
                missing_alerts.append(f"verifier_unregistered:{spec.verifier_id}")
                continue
            tasks.append(self._run_one(verifier, spec, bundle, timeout_s))

        raw_outcomes = await asyncio.gather(*tasks) if tasks else []
        results: list[VerifierResult] = list(extra_results or [])
        alerts: list[str] = list(missing_alerts)
        degraded_reasons: list[str] = []
        for res, res_alerts, res_degraded in raw_outcomes:
            results.append(res)
            alerts.extend(res_alerts)
            degraded_reasons.extend(res_degraded)

        reward, active_weight = compute_cumulative_reward(results)
        has_verifier_errors = any(r.errored for r in results)

        blocking_results = [
            r
            for r in results
            if r.mode in ("pre_action", "pre_delivery")
            and not r.skipped
            and not r.not_evaluatable
        ]
        passed_all_blocking = all(r.passed for r in blocking_results)

        # Compute assurance_level and propagate degraded/failed_closed state onto ExecutionBundle
        assurance_level: AssuranceLevel = "full"
        if any(r.errored and not r.passed for r in results):
            assurance_level = "failed_closed"
        elif degraded_reasons:
            assurance_level = "degraded"

        if assurance_level == "failed_closed":
            bundle.assurance_level = "failed_closed"
        elif assurance_level == "degraded" and bundle.assurance_level == "full":
            bundle.assurance_level = "degraded"

        for reason in degraded_reasons:
            if reason not in bundle.degraded_reasons:
                bundle.degraded_reasons.append(reason)

        return EvaluationRecord(
            trace_id=bundle.trace_id,
            agent_id=bundle.agent_id,
            agent_version=bundle.agent_version,
            stage=stage,
            results=results,
            cumulative_reward=reward,
            active_weight_sum=active_weight,
            alerts=alerts,
            passed_all_blocking=passed_all_blocking,
            assurance_level=assurance_level,
            degraded_reasons=degraded_reasons,
            has_verifier_errors=has_verifier_errors,
            bundle_digest=agent_bundle.bundle_digest,
            evaluator_digest=agent_bundle.protected_digest,
            judge_models=get_judge_models(agent_bundle),
            judge_prompt_hash=compute_judge_prompt_hash(agent_bundle),
            git_sha=get_git_sha(),
        )
