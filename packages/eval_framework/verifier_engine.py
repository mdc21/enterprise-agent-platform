"""Async Verifier Engine with activation conditions, timeout fail-safe, and reward math.

Implements:
- Verifier contract: should_run(bundle) -> bool, evaluate(bundle, spec) -> VerifierResult
- Weighted cumulative reward: Reward = Sum(Wi * Si) / Sum(Wi), excluding inactive verifiers
- Blocking timeout fail-safe: falls back to deterministic checks + logs `verifier_timeout` alert
- Cross-Model Isolation enforcement between generator and LLM-as-a-judge verifiers
"""

from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from typing import Literal

from eval_framework.llm_gateway import assert_cross_model_isolation
from eval_framework.schemas import (
    AgentBundle,
    EvaluationRecord,
    ExecutionBundle,
    VerifierKind,
    VerifierMode,
    VerifierResult,
    VerifierSpec,
)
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
    """Compute normalized weighted average over active verifiers only (Functional Spec Sec 5).

    Reward = Sum(Wi * Si) / Sum(Wi), excluding skipped or timed-out verifiers.
    Returns (cumulative_reward, active_weight_sum).
    """
    active = [r for r in results if not r.skipped and not r.timed_out and r.weight > 0.0]
    weight_sum = sum(r.weight for r in active)
    if weight_sum <= 0.0:
        return 1.0, 0.0
    weighted_sum = sum(r.weight * r.score for r in active)
    reward = max(0.0, min(1.0, weighted_sum / weight_sum))
    return round(reward, 6), round(weight_sum, 6)


class VerifierEngine:
    """Executes verifiers concurrently with activation checks, timeouts, and reward math."""

    def __init__(
        self,
        registry: VerifierRegistry,
        *,
        trace_store: TraceStore | None = None,
    ) -> None:
        self.registry = registry
        self.trace_store = trace_store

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

    async def _run_one(
        self,
        verifier: Verifier,
        spec: VerifierSpec,
        bundle: ExecutionBundle,
        timeout_seconds: float | None,
    ) -> tuple[VerifierResult, list[str]]:
        alerts: list[str] = []
        if not verifier.should_run(bundle):
            return (
                VerifierResult(
                    verifier_id=spec.verifier_id,
                    mode=spec.mode,
                    score=1.0,
                    passed=True,
                    explanation="Skipped: activation condition not met.",
                    latency_ms=0.0,
                    skipped=True,
                    weight=spec.weight,
                    threshold=spec.threshold,
                ),
                alerts,
            )

        t0 = time.perf_counter()
        try:
            coro = verifier.evaluate(bundle, spec)
            if timeout_seconds is not None and spec.kind != "deterministic":
                result = await asyncio.wait_for(coro, timeout=timeout_seconds)
            else:
                result = await coro

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            score = max(0.0, min(1.0, float(result.score)))
            passed = bool(result.passed and score >= spec.threshold)
            normalized = result.model_copy(
                update={
                    "mode": spec.mode,
                    "score": round(score, 4),
                    "passed": passed,
                    "weight": spec.weight,
                    "threshold": spec.threshold,
                    "latency_ms": round(result.latency_ms or elapsed_ms, 2),
                }
            )
            return normalized, alerts

        except asyncio.TimeoutError:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            alert = f"verifier_timeout:{spec.verifier_id}"
            alerts.append(alert)
            logger.warning(
                "Blocking verifier %s timed out after %.1fms; falling back to deterministic checks.",
                spec.verifier_id,
                elapsed_ms,
            )
            if self.trace_store is not None:
                self.trace_store.log_audit_event(
                    "verifier_timeout",
                    {
                        "trace_id": bundle.trace_id,
                        "verifier_id": spec.verifier_id,
                        "timeout_ms": round((timeout_seconds or 0.0) * 1000.0, 1),
                        "elapsed_ms": round(elapsed_ms, 2),
                    },
                )
            return (
                VerifierResult(
                    verifier_id=spec.verifier_id,
                    mode=spec.mode,
                    score=0.0,
                    passed=True,  # Fail-safe: do not crash chat; deterministic checks decide
                    explanation=(
                        f"verifier_timeout: exceeded {int((timeout_seconds or 0) * 1000)}ms "
                        "blocking budget; fell back to deterministic verifiers."
                    ),
                    latency_ms=round(elapsed_ms, 2),
                    skipped=True,
                    timed_out=True,
                    weight=spec.weight,
                    threshold=spec.threshold,
                ),
                alerts,
            )

        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            alert = f"verifier_error:{spec.verifier_id}"
            alerts.append(alert)
            logger.exception("Verifier %s raised an unexpected error", spec.verifier_id)
            if self.trace_store is not None:
                self.trace_store.log_audit_event(
                    "verifier_error",
                    {
                        "trace_id": bundle.trace_id,
                        "verifier_id": spec.verifier_id,
                        "error": str(exc),
                    },
                )
            return (
                VerifierResult(
                    verifier_id=spec.verifier_id,
                    mode=spec.mode,
                    score=0.0,
                    passed=False,
                    explanation=f"Verifier error ({type(exc).__name__}): {exc}",
                    latency_ms=round(elapsed_ms, 2),
                    skipped=True,
                    weight=spec.weight,
                    threshold=spec.threshold,
                ),
                alerts,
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
        for res, res_alerts in raw_outcomes:
            results.append(res)
            alerts.extend(res_alerts)

        reward, active_weight = compute_cumulative_reward(results)
        blocking_results = [
            r
            for r in results
            if r.mode in ("pre_action", "pre_delivery") and not r.skipped and not r.timed_out
        ]
        passed_all_blocking = all(r.passed for r in blocking_results)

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
        )
