"""Level 1 Shadow Auditing helper for external repositories (`pip install eval-framework`).

Lets any external Python agent get zero-infra PII-redacted tracing, hash-chained audit
logging, post-event verifier scoring, and regression capture in ~5 lines without adopting
the full AgentBundle directory structure first.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eval_framework.schemas import (
    AgentBundle,
    AgentManifest,
    EvaluationRecord,
    ExecutionBundle,
    ModelRoutingConfig,
    ProtectedPolicyBundle,
    RegressionCandidate,
    UserContext,
    VerifierSpec,
)
from eval_framework.trace_store import SQLiteTraceStore, TraceStore
from eval_framework.verifier_engine import Verifier, VerifierEngine, VerifierRegistry


class ShadowAuditor:
    """Drop-in Level 1 shadow auditing wrapper for external agents."""

    def __init__(
        self,
        *,
        agent_id: str,
        agent_version: str = "v1",
        store: TraceStore | None = None,
        store_dir: Path | str = ".eval_store",
        verifiers: list[tuple[Verifier, VerifierSpec]] | None = None,
        regression_threshold: float = 0.70,
        generator_model: str = "external/unknown",
        judge_model: str = "mock/external_judge",
    ) -> None:
        self.agent_id = agent_id
        self.agent_version = agent_version
        self.store: TraceStore = store or SQLiteTraceStore(store_dir)
        self.regression_threshold = regression_threshold

        registry = VerifierRegistry()
        specs: list[VerifierSpec] = []
        for verifier, spec in verifiers or []:
            registry.register(verifier)
            specs.append(spec)

        self.engine = VerifierEngine(registry, trace_store=self.store)
        self._bundle = AgentBundle(
            manifest=AgentManifest(
                agent_id=agent_id,
                version=agent_version,
                regression_reward_threshold=regression_threshold,
                model_routing=ModelRoutingConfig(
                    generator_model=generator_model,
                    fast_judge_model=judge_model,
                    cross_model_judge_model=judge_model,
                    fixer_model=judge_model,
                    enforce_cross_model_isolation=False,
                ),
            ),
            verifiers=specs,
            protected_policy=ProtectedPolicyBundle(verifiers=specs),
        )

    async def record_and_audit(
        self,
        *,
        task_input: str,
        output: str,
        user_id: str = "external_user",
        roles: list[str] | None = None,
        latency_ms: float = 0.0,
        cost_usd: float = 0.0,
        domain_artifacts: dict[str, Any] | None = None,
        environment: str = "production",
    ) -> tuple[ExecutionBundle, EvaluationRecord]:
        """Persist a PII-redacted ExecutionBundle, score registered verifiers, capture regressions."""
        exec_bundle = ExecutionBundle(
            agent_id=self.agent_id,
            agent_version=self.agent_version,
            environment="production" if environment == "production" else "offline_eval",
            task_input=task_input,
            output=output,
            user_context=UserContext(user_id=user_id, roles=list(roles or ["internal"])),
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            domain_artifacts=dict(domain_artifacts or {}),
        )
        await self.store.asave_trace(exec_bundle)
        eval_rec = await self.engine.evaluate_stage(
            exec_bundle,
            self._bundle,
            modes=("pre_delivery", "async_post"),
            stage="async_post",
            enforce_blocking_timeout=False,
        )
        await self.store.asave_evaluation(eval_rec, bundle=exec_bundle)

        if eval_rec.results and (
            eval_rec.cumulative_reward < self.regression_threshold
            or eval_rec.has_verifier_errors
        ):
            await self.store.aenqueue_regression_candidate(
                RegressionCandidate(
                    trace_id=exec_bundle.trace_id,
                    agent_id=self.agent_id,
                    agent_version=self.agent_version,
                    task_input=exec_bundle.task_input,
                    output=exec_bundle.output,
                    domain_artifacts=exec_bundle.domain_artifacts,
                    cumulative_reward=eval_rec.cumulative_reward,
                    failure_tags=[
                        f"failed:{r.verifier_id}"
                        for r in eval_rec.results
                        if not r.skipped and not r.passed
                    ],
                    trigger_reason=f"shadow_reward<{self.regression_threshold:.2f}",
                )
            )
        return exec_bundle, eval_rec
