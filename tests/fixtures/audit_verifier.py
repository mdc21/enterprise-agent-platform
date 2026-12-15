"""Independent AuditChainVerifier and SanitizedStoreFixture (with 12 historical error-pass rows)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval_framework.schemas import (
    EvaluationRecord,
    ExecutionBundle,
    UserContext,
    VerifierResult,
)
from eval_framework.trace_store import GENESIS_HASH, SQLiteTraceStore


@dataclass
class IndependentVerifyResult:
    valid: bool
    checked_events: int
    first_bad_seq: int | None = None
    reason: str = ""


class AuditChainVerifier:
    """Independent test-side SHA-256 chain verifier sharing zero verification logic with TraceStore."""

    @staticmethod
    def verify_jsonl(jsonl_path: Path) -> IndependentVerifyResult:
        if not jsonl_path.exists():
            return IndependentVerifyResult(valid=True, checked_events=0)
        lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        prev_hash = GENESIS_HASH
        expected_seq = 1
        for idx, raw in enumerate(lines, start=1):
            ev = json.loads(raw)
            seq = int(ev.get("seq", -1))
            if seq != expected_seq:
                return IndependentVerifyResult(
                    valid=False,
                    checked_events=idx,
                    first_bad_seq=expected_seq,
                    reason=f"Sequence gap/disorder at line {idx}: expected {expected_seq}, got {seq}",
                )
            if ev.get("prev_hash") != prev_hash:
                return IndependentVerifyResult(
                    valid=False,
                    checked_events=idx,
                    first_bad_seq=seq,
                    reason=f"prev_hash mismatch at seq {seq}",
                )
            canonical = json.dumps(ev.get("payload", {}), sort_keys=True, separators=(",", ":"))
            p_digest = ev.get("payload_digest")
            material = (
                f"{seq}|{ev['timestamp']}|{ev['event_type']}|{p_digest}|{prev_hash}"
                if p_digest
                else f"{seq}|{ev['timestamp']}|{ev['event_type']}|{canonical}|{prev_hash}"
            )
            computed = hashlib.sha256(material.encode("utf-8")).hexdigest()
            if computed != ev.get("hash"):
                return IndependentVerifyResult(
                    valid=False,
                    checked_events=idx,
                    first_bad_seq=seq,
                    reason=f"hash mismatch at seq {seq}",
                )
            prev_hash = computed
            expected_seq += 1
        return IndependentVerifyResult(valid=True, checked_events=len(lines))


class SanitizedStoreFixture:
    """Sanitized store fixture containing historical error-passed evaluations & clean traces."""

    @staticmethod
    def historical_error_passed_evaluations(count: int = 12) -> list[dict[str, Any]]:
        """Return 12 historical records where an LLM judge errored (404/timeout) yet passed silently."""
        rows: list[dict[str, Any]] = []
        for i in range(count):
            rows.append(
                {
                    "trace_id": f"hist-err-{i:03d}",
                    "task_input": f"Sanitized historical employee policy query #{i}",
                    "output": "Employees receive a $750 annual stipend [HR-REMOTE-2026-v3].",
                    "legacy_passed_all_blocking": True,
                    "legacy_skipped_error": "HTTP 404 model not found from legacy judge",
                    "legacy_assurance_level": "full",
                }
            )
        return rows

    @staticmethod
    def populate_store(store_dir: Path, *, num_traces: int = 6) -> SQLiteTraceStore:
        store = SQLiteTraceStore(store_dir)
        for i in range(num_traces):
            eb = ExecutionBundle(
                trace_id=f"sanitized-trace-{i:03d}",
                agent_id="rag_km_agent" if i % 2 == 0 else "it_crm_agent",
                agent_version="v1",
                environment="production",
                task_input=f"Sanitized query {i} for calibration",
                output=f"Sanitized response {i} [HR-REMOTE-2026-v3].",
                user_context=UserContext(user_id=f"sanitized_user_{i}", roles=["internal"]),
                assurance_level="full",
            )
            store.save_trace(eb, redact_pii=True)
            rec = EvaluationRecord(
                trace_id=eb.trace_id,
                agent_id=eb.agent_id,
                agent_version=eb.agent_version,
                stage="pre_delivery",
                cumulative_reward=0.95,
                passed_all_blocking=True,
                assurance_level="full",
                results=[
                    VerifierResult(
                        verifier_id="citation_validity",
                        mode="pre_delivery",
                        score=1.0,
                        passed=True,
                        explanation="Verified sanitized citation.",
                    )
                ],
            )
            store.save_evaluation(rec, bundle=eb, calibration_sample_rate=0.0)
        return store
