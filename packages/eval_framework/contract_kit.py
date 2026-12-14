"""Reusable Interface Contract Test Kit (Phase 4 Wave A — Item A2).

Every backend implementation of `EnvironmentAdapter`, `TraceStore`, `AgentTurnCallback`,
`JobQueue`, and `AgentPlugin` can be verified against these shared async contract checks.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from eval_framework.adapters.base import EnvironmentAdapter
from eval_framework.contracts import AgentTurnCallback, JobQueue
from eval_framework.schemas import (
    EvaluationRecord,
    ExecutionBundle,
    HITLApprovalRecord,
    RegressionCandidate,
    VerifierResult,
)
from eval_framework.trace_store import TraceStore


async def verify_environment_adapter_contract(
    adapter_factory: Callable[[], EnvironmentAdapter],
    sample_seed: dict[str, Any] | None = None,
) -> None:
    """Verify async lifecycle & side-effect-free capture_state on any EnvironmentAdapter."""
    adapter = adapter_factory()
    await adapter.asetup(sample_seed or {"task_id": "contract_t1", "trial_index": 0})
    try:
        tools = await adapter.aget_tools()
        assert isinstance(tools, dict) and len(tools) >= 1
        assert all(callable(fn) for fn in tools.values())

        # capture_state MUST be side-effect-free (idempotent across repeated reads)
        state_1 = await adapter.acapture_state()
        state_2 = await adapter.acapture_state()
        assert isinstance(state_1, dict) and state_1
        assert state_1 == state_2, (
            "EnvironmentAdapter.capture_state() is not side-effect-free: "
            "two consecutive calls returned different states."
        )
    finally:
        await adapter.ateardown()


async def verify_trace_store_contract(store: TraceStore, tmp_dir: Path) -> None:
    """Verify async TraceStore contract: revisions, redaction, calibration, HITL, hash chain."""
    # 1. Trace save + immutable revisions + PII redaction on production traces
    eb1 = ExecutionBundle(
        agent_id="contract_agent",
        agent_version="v1",
        environment="production",
        task_input="Contact alice@example.com regarding order",
        output="Initial output",
    )
    tid = await store.asave_trace(eb1)
    assert tid == eb1.trace_id
    eb2 = eb1.model_copy(update={"output": "Updated post-HITL output"})
    await store.asave_trace(eb2)

    latest = await store.aget_trace(tid)
    assert latest is not None
    assert "[REDACTED_EMAIL]" in latest.task_input
    assert latest.output == "Updated post-HITL output"
    revs = await store.aget_trace_revisions(tid)
    assert len(revs) == 2

    # 2. Evaluation save + judge explanation PII redaction + calibration ternary double-scoring
    ev = EvaluationRecord(
        trace_id=tid,
        agent_id="contract_agent",
        agent_version="v1",
        stage="async_post",
        cumulative_reward=0.9,
        results=[
            VerifierResult(
                verifier_id="v_check",
                score=1.0,
                passed=True,
                explanation="Verified for alice@example.com",
                weight=1.0,
            )
        ],
    )
    await store.asave_evaluation(ev, bundle=eb1, calibration_sample_rate=1.0)
    saved_evals = await store.aget_evaluations(tid)
    assert len(saved_evals) == 1
    assert "alice@example.com" not in saved_evals[0].results[0].explanation

    cal_items = await store.alist_calibration_items(status="pending")
    assert len(cal_items) >= 1
    audit_id = cal_items[0].audit_id
    r1 = await store.arecord_human_calibration(audit_id, {"v_check": 1.0}, "ok", actor_id="rev_1")
    r2 = await store.arecord_human_calibration(audit_id, {"v_check": 0.5}, "partial", actor_id="rev_2")
    assert len(r1.reviews) == 1 and len(r2.reviews) == 2

    # 3. Regression queue requires explicit review before promote
    cid = await store.aenqueue_regression_candidate(
        RegressionCandidate(
            trace_id=tid,
            agent_id="contract_agent",
            agent_version="v1",
            task_input="Failure sample",
            cumulative_reward=0.3,
            trigger_reason="low_reward",
        )
    )
    await store.areview_regression_candidate(
        cid, reviewer_id="rev_1", decision="approved", notes="confirmed"
    )
    out_jsonl = tmp_dir / "contract_failures.jsonl"
    await store.apromote_regression_candidate_to_jsonl(cid, out_jsonl, actor_id="rev_1")
    assert out_jsonl.exists()

    # 4. HITL approval four-eyes & idempotent execution
    aid = await store.acreate_approval(
        HITLApprovalRecord(
            trace_id=tid,
            agent_id="contract_agent",
            agent_version="v1",
            requester_id="req_user",
            tool_name="issue_refund",
            arguments={"amount_usd": 900},
            idempotency_key="idem-contract-1",
            reason_code="LIMIT_EXCEEDED",
            reason="Over limit",
        )
    )
    decided = await store.adecide_approval(aid, approver_id="mgr_user", decision="approved")
    assert decided.status == "approved"
    executed = await store.amark_approval_executed(aid, actor_id="mgr_user", result={"ok": True})
    assert executed.executed_at is not None

    # 5. Audit chain verifies cleanly
    chain = await store.averify_audit_chain()
    assert chain.valid is True
    assert chain.db_events >= 5


async def verify_agent_turn_callback_contract(
    callback: AgentTurnCallback,
    sample_input: str = "Contract smoke query",
) -> ExecutionBundle:
    """Verify an online AgentTurnCallback conforms to the formal Protocol."""
    assert isinstance(callback, AgentTurnCallback)
    bundle = await callback(sample_input, None, 0)
    assert isinstance(bundle, ExecutionBundle)
    assert bundle.schema_version == "1.0"
    assert bundle.task_input
    return bundle


async def verify_job_queue_contract(queue: JobQueue) -> None:
    """Verify minimal JobQueue enqueue + drain lifecycle."""
    assert isinstance(queue, JobQueue)
    job_id = await queue.enqueue("async_grade", "trace-contract-1", {"agent_id": "test"})
    assert isinstance(job_id, str) and job_id
    await queue.drain()


async def verify_durable_job_queue_contract(queue: Any) -> None:
    """Verify full DurableJobQueue contract: no-PII, idempotency, leasing, backoff, DLQ."""
    from datetime import datetime, timedelta, timezone

    from eval_framework.job_queue import DurableJobQueue

    assert isinstance(queue, DurableJobQueue)
    assert isinstance(queue, JobQueue)

    # 1. C3: Raw payload / PII rejected at enqueue time
    for bad_meta in (
        {"task_input": "raw user prompt"},
        {"note": "contact alice@example.com"},
    ):
        try:
            await queue.enqueue("stage2_grade", "t-pii", bad_meta)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError rejecting raw payload/PII: {bad_meta}")

    # 2. C2: Idempotent deduplication returns identical job_id
    meta = {"agent_id": "rag_km_agent", "verifier_ids": ["v1", "v2"], "evaluator_digest": "dig1"}
    jid1 = await queue.enqueue("stage2_grade", "trace-idem-1", meta, max_attempts=2)
    jid2 = await queue.enqueue("stage2_grade", "trace-idem-1", meta, max_attempts=2)
    assert jid1 == jid2

    # 3. Claim -> crash (lease expires) -> second worker reclaims
    t0 = datetime.now(timezone.utc) + timedelta(seconds=1)
    claimed_1 = await queue.claim_next("worker-1", lease_seconds=30.0, now=t0)
    assert claimed_1 is not None and claimed_1.job_id == jid1 and claimed_1.attempts == 1
    assert await queue.claim_next("worker-2", lease_seconds=30.0, now=t0 + timedelta(seconds=10)) is None

    reclaimed = await queue.claim_next("worker-2", lease_seconds=30.0, now=t0 + timedelta(seconds=35))
    assert reclaimed is not None and reclaimed.job_id == jid1 and reclaimed.attempts == 2
    assert reclaimed.worker_id == "worker-2"

    # 4. Fail at max_attempts -> moves to dead_letter -> operator requeues -> ack succeeds
    dlq_job = await queue.fail(jid1, "Simulated crash for alice@example.com", now=t0 + timedelta(seconds=36))
    assert dlq_job.status == "dead_letter"
    assert "alice@example.com" not in dlq_job.last_error
    assert any(j.job_id == jid1 for j in await queue.list_dead_letters())

    requeued = await queue.requeue_dead_letter(jid1)
    assert requeued.status == "queued" and requeued.attempts == 0

    claimed_3 = await queue.claim_next("worker-3", lease_seconds=30.0)
    assert claimed_3 is not None and claimed_3.job_id == jid1
    done = await queue.ack(jid1, result_summary={"eval_id": "ev-1", "cumulative_reward": 0.95})
    assert done.status == "succeeded"
    fetched = await queue.get_job(jid1)
    assert fetched is not None and fetched.status == "succeeded"
