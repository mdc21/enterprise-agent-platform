"""Durable Background Worker & Idempotent Job Handlers (Phase 4 Wave C — C2 & C3).

Supports:
- `stage2_grade`: Reads already-redacted trace by `trace_id` from TraceStore, runs
  `async_post` verifiers, and writes evaluation with `idempotency_key` so killing a
  worker mid-run produces ZERO duplicate evaluations.
- `benchmark_run`: Resumes N=3 variance benchmarks from per-trial `checkpoint_path`.
- `fixer_run`: Resumes Six-Step Fixer runs from per-trial checkpoints.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any
from uuid import uuid4

from eval_framework.job_queue import (
    DurableJobQueue,
    compute_job_idempotency_key,
)
from eval_framework.schemas import (
    AgentBundle,
    ExecutionBundle,
    JobRecord,
    RegressionCandidate,
)
from eval_framework.trace_store import TraceStore
from eval_framework.verifier_engine import VerifierEngine

logger = logging.getLogger(__name__)

JobHandler = Callable[[JobRecord], Awaitable[dict[str, Any] | None]]


async def enqueue_stage2_grade_job(
    queue: DurableJobQueue,
    *,
    trace_id: str,
    agent_bundle: AgentBundle,
    max_attempts: int = 3,
) -> str:
    """Enqueue an ID-only, idempotent Stage 2 async grading job (zero PII in queue)."""
    verifier_ids = sorted(
        v.verifier_id for v in agent_bundle.verifiers if v.enabled and v.mode == "async_post"
    )
    evaluator_digest = agent_bundle.protected_digest
    idem_key = compute_job_idempotency_key(
        job_type="stage2_grade",
        ref_id=trace_id,
        verifier_ids=verifier_ids,
        evaluator_digest=evaluator_digest,
    )
    return await queue.enqueue(
        "stage2_grade",
        trace_id,
        metadata={
            "agent_id": agent_bundle.manifest.agent_id,
            "agent_version": agent_bundle.manifest.version,
            "evaluator_digest": evaluator_digest,
            "verifier_ids": verifier_ids,
        },
        idempotency_key=idem_key,
        max_attempts=max_attempts,
    )


async def enqueue_benchmark_job(
    queue: DurableJobQueue,
    *,
    run_id: str,
    agent_id: str,
    agent_version: str,
    suite_name: str,
    evaluator_digest: str,
    checkpoint_path: str,
    trials: int = 3,
    max_attempts: int = 3,
) -> str:
    """Enqueue an idempotent, checkpoint-resumable offline benchmark job."""
    idem_key = compute_job_idempotency_key(
        job_type="benchmark_run",
        ref_id=f"{run_id}:{suite_name}:{agent_version}",
        verifier_ids=[f"trials={trials}"],
        evaluator_digest=evaluator_digest,
    )
    return await queue.enqueue(
        "benchmark_run",
        run_id,
        metadata={
            "agent_id": agent_id,
            "agent_version": agent_version,
            "suite_name": suite_name,
            "evaluator_digest": evaluator_digest,
            "trials": trials,
        },
        idempotency_key=idem_key,
        max_attempts=max_attempts,
        checkpoint_path=checkpoint_path,
    )


async def enqueue_fixer_job(
    queue: DurableJobQueue,
    *,
    run_id: str,
    agent_id: str,
    baseline_version: str,
    evaluator_digest: str,
    checkpoint_path: str,
    trials: int = 3,
    max_attempts: int = 3,
) -> str:
    """Enqueue an idempotent, checkpoint-resumable Six-Step Fixer job."""
    idem_key = compute_job_idempotency_key(
        job_type="fixer_run",
        ref_id=f"{run_id}:{baseline_version}",
        verifier_ids=[f"trials={trials}"],
        evaluator_digest=evaluator_digest,
    )
    return await queue.enqueue(
        "fixer_run",
        run_id,
        metadata={
            "agent_id": agent_id,
            "baseline_version": baseline_version,
            "evaluator_digest": evaluator_digest,
            "trials": trials,
        },
        idempotency_key=idem_key,
        max_attempts=max_attempts,
        checkpoint_path=checkpoint_path,
    )


def make_stage2_grade_handler(
    *,
    trace_store: TraceStore,
    resolve_agent_bundle: Callable[[str, str], AgentBundle],
    build_verifier_engine: Callable[[AgentBundle], VerifierEngine],
) -> JobHandler:
    """Build a crash-safe, idempotent Stage 2 grading handler.

    Reads the already-redacted trace from TraceStore by `job.ref_id` (trace_id),
    runs `async_post` verifiers, and saves with `idempotency_key=job.idempotency_key`
    so worker crashes before `ack()` never produce duplicate evaluations.
    """

    async def _handle(job: JobRecord) -> dict[str, Any]:
        trace_id = job.ref_id
        bundle: ExecutionBundle | None = await trace_store.aget_trace(trace_id)
        if bundle is None:
            raise LookupError(f"Trace '{trace_id}' not found in TraceStore for stage2_grade job.")

        agent_id = str(job.metadata.get("agent_id") or bundle.agent_id)
        agent_version = str(job.metadata.get("agent_version") or bundle.agent_version)
        agent_bundle = resolve_agent_bundle(agent_id, agent_version)
        engine = build_verifier_engine(agent_bundle)

        existing_evals = await trace_store.aget_evaluations(trace_id)
        pre_results = []
        for ev in existing_evals:
            if ev.stage == "pre_delivery":
                pre_results = list(ev.results)

        full_eval = await engine.evaluate_stage(
            bundle,
            agent_bundle,
            modes=("async_post",),
            stage="async_post",
            enforce_blocking_timeout=False,
            extra_results=pre_results,
        )
        full_eval = full_eval.model_copy(update={"idempotency_key": job.idempotency_key})

        saved_eval_id = await trace_store.asave_evaluation(
            full_eval,
            bundle=bundle,
            calibration_sample_rate=agent_bundle.manifest.calibration_sample_rate,
        )

        reward_threshold = agent_bundle.manifest.regression_reward_threshold
        if (
            full_eval.cumulative_reward < reward_threshold
            or bundle.fallback_triggered
            or bundle.hitl_escalated
            or full_eval.has_verifier_errors
        ):
            failure_tags = [
                f"failed:{r.verifier_id}"
                for r in full_eval.results
                if not r.skipped and not r.passed
            ]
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
                cumulative_reward=full_eval.cumulative_reward,
                failure_tags=failure_tags,
                trigger_reason=f"worker_stage2_grade:reward={full_eval.cumulative_reward:.3f}",
            )
            await trace_store.aenqueue_regression_candidate(candidate)

        return {
            "eval_id": saved_eval_id,
            "trace_id": trace_id,
            "cumulative_reward": full_eval.cumulative_reward,
            "assurance_level": full_eval.assurance_level,
        }

    return _handle


class DurableWorker:
    """Async competing-consumer worker polling DurableJobQueue with retry/backoff & DLQ."""

    def __init__(
        self,
        queue: DurableJobQueue,
        *,
        worker_id: str | None = None,
        lease_seconds: float = 60.0,
        base_backoff_seconds: float = 2.0,
        max_backoff_seconds: float = 300.0,
        poll_interval_seconds: float = 0.25,
    ) -> None:
        self.queue = queue
        self.worker_id = worker_id or f"worker-{uuid4().hex[:8]}"
        self.lease_seconds = lease_seconds
        self.base_backoff_seconds = base_backoff_seconds
        self.max_backoff_seconds = max_backoff_seconds
        self.poll_interval_seconds = max(0.05, poll_interval_seconds)
        self._handlers: dict[str, JobHandler] = {}
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    def register_handler(self, job_type: str, handler: JobHandler) -> None:
        self._handlers[job_type] = handler

    async def process_one(
        self,
        *,
        job_types: list[str] | None = None,
        now: datetime | None = None,
    ) -> JobRecord | None:
        """Claim and execute a single ready job. Returns updated JobRecord or None."""
        job = await self.queue.claim_next(
            self.worker_id,
            lease_seconds=self.lease_seconds,
            job_types=job_types,
            now=now,
        )
        if job is None:
            return None

        handler = self._handlers.get(job.job_type)
        if handler is None:
            return await self.queue.fail(
                job.job_id,
                f"No handler registered for job_type '{job.job_type}'.",
                base_backoff_seconds=self.base_backoff_seconds,
                max_backoff_seconds=self.max_backoff_seconds,
                now=now,
            )

        try:
            summary = await handler(job)
        except Exception as exc:  # noqa: BLE001 - worker must catch handler errors for retry/DLQ
            logger.warning(
                "Worker %s failed job %s (%s, attempt %d/%d): %s",
                self.worker_id,
                job.job_id,
                job.job_type,
                job.attempts,
                job.max_attempts,
                exc,
            )
            return await self.queue.fail(
                job.job_id,
                f"{type(exc).__name__}: {exc}",
                base_backoff_seconds=self.base_backoff_seconds,
                max_backoff_seconds=self.max_backoff_seconds,
                now=now,
            )

        return await self.queue.ack(job.job_id, result_summary=summary)

    def start(self, *, job_types: list[str] | None = None) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(
            self._run_loop(job_types=job_types),
            name=f"eval_durable_worker_{self.worker_id}",
        )

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _run_loop(self, *, job_types: list[str] | None = None) -> None:
        while not self._stop_event.is_set():
            try:
                processed = await self.process_one(job_types=job_types)
                if processed is not None:
                    continue
            except Exception:
                logger.exception("DurableWorker %s poll error.", self.worker_id)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.poll_interval_seconds)
