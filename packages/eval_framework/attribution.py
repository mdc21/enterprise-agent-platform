"""Root-Cause Fault Attribution Engine (Phase 5 WS2: R2.1–R2.7).

Decides WHERE a failure came from BEFORE proposing any configuration change so
infrastructure outages and evaluator/spec issues are never "fixed" via prompt edits:
- Taxonomy v1 (8 classes): INSTRUCTION, RETRIEVAL, TOOL, ENVIRONMENT, MODEL, JUDGE, SPEC, UNKNOWN
- 4-layer attribution waterfall (R2.2):
  1. Deterministic rules (error codes, 429/404/timeout, empty/stale retrieval, tool errors)
  2. Counterfactual offline replay under a replay budget (e.g. gold context fixes output -> RETRIEVAL)
  3. Isolated-family LLM classifier constrained to taxonomy + evidence pointers
  4. Human override (verified actor identity)
- Calibration reliability check (R2.3): unverified/disagreeing judge reduces confidence in
  agent-side causes and elevates JUDGE.
- Fixer & reward isolation (R2.4, R2.5): ENVIRONMENT, JUDGE, SPEC never enter Fixer inputs or
  penalize agent quality scores.
- Quality gate (R2.6): per-class precision >= 0.80 required for automatic Fixer routing.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from eval_framework.adapters.base import EnvironmentAdapter
from eval_framework.llm_gateway import LLMGateway, assert_attribution_isolation
from eval_framework.schemas import (
    ATTRIBUTABLE_NON_AGENT_CAUSES,
    AgentBundle,
    AttributionCandidate,
    AttributionCause,
    AttributionRecord,
    BenchmarkTask,
    EvaluationRecord,
    ExecutionBundle,
)
from eval_framework.trace_store import TraceStore

TAXONOMY_V1: tuple[AttributionCause, ...] = (
    "INSTRUCTION",
    "RETRIEVAL",
    "TOOL",
    "ENVIRONMENT",
    "MODEL",
    "JUDGE",
    "SPEC",
    "UNKNOWN",
)

ROUTING_TARGET_BY_CAUSE: dict[AttributionCause, str] = {
    "INSTRUCTION": "prompt_patches",
    "RETRIEVAL": "retrieval_config",
    "TOOL": "tool_descriptions_or_retry",
    "ENVIRONMENT": "incident_record",
    "MODEL": "model_recommendation",
    "JUDGE": "calibration_queue",
    "SPEC": "dataset_review",
    "UNKNOWN": "human_triage",
}


class ClassPrecisionRecall(BaseModel):
    cause: AttributionCause
    tp: int = 0
    fp: int = 0
    fn: int = 0
    precision: float = 0.0
    recall: float = 0.0
    meets_automation_threshold: bool = False


class AttributionQualityReport(BaseModel):
    """Per-class precision & recall measured against labeled failures (R2.6)."""

    total_labeled: int = 0
    precision_threshold: float = 0.80
    per_class: dict[str, ClassPrecisionRecall] = Field(default_factory=dict)
    blocked_classes_for_automation: list[str] = Field(default_factory=list)


class AttributionValidationError(ValueError):
    """Raised when attribution evidence pointers, tenant scoping, or LLM output fail validation."""


def _rank_dedup(candidates: list[AttributionCandidate]) -> list[AttributionCandidate]:
    best: dict[AttributionCause, AttributionCandidate] = {}
    for c in candidates:
        prev = best.get(c.cause)
        if prev is None or c.confidence > prev.confidence:
            best[c.cause] = c
    taxonomy_order = {c: idx for idx, c in enumerate(TAXONOMY_V1)}
    return sorted(
        best.values(),
        key=lambda item: (-round(item.confidence, 6), taxonomy_order.get(item.cause, 99), item.method),
    )


def validate_evidence_pointers(
    record: AttributionRecord,
    *,
    bundle: ExecutionBundle,
    eval_record: EvaluationRecord | None = None,
) -> None:
    """Verify every attribution evidence pointer resolves to a same-tenant existing object (R2.1)."""
    if record.tenant_id != bundle.tenant_id:
        raise AttributionValidationError(
            f"Tenant mismatch on attribution '{record.attribution_id}': "
            f"{record.tenant_id} != {bundle.tenant_id}."
        )
    valid_refs: set[str] = {"eval_explanation", "output:default_agent_failure"}
    for sid in bundle.metadata.get("span_ids", []):
        valid_refs.add(str(sid))
        valid_refs.add(f"span:{sid}")
    for tc in bundle.tool_calls:
        valid_refs.add(f"tool:{tc.tool_name}")
    for ak in bundle.domain_artifacts:
        valid_refs.add(f"artifact:{ak}")
    if eval_record is not None:
        if eval_record.tenant_id != bundle.tenant_id:
            raise AttributionValidationError("Cross-tenant EvaluationRecord pointer rejected.")
        for r in eval_record.results:
            valid_refs.add(f"verifier:{r.verifier_id}")

    for cand in record.candidates:
        for ptr in cand.evidence_pointers:
            if ptr.startswith(("human_override:", "counterfactual:", "unverified_judge:", "calibration_disagreement:")):
                continue
            if ptr not in valid_refs:
                raise AttributionValidationError(
                    f"Dangling or cross-tenant attribution evidence pointer '{ptr}'."
                )


class FaultAttributionEngine:
    """Layered WS2 Fault Attribution Engine enforcing calibration & precision gates."""

    def __init__(
        self,
        *,
        llm_gateway: LLMGateway | None = None,
        precision_threshold: float = 0.80,
        attribution_store: AttributionStore | None = None,
    ) -> None:
        self.llm_gateway = llm_gateway
        self.precision_threshold = precision_threshold
        self.attribution_store = attribution_store

    def _layer1_deterministic(
        self,
        bundle: ExecutionBundle,
        eval_record: EvaluationRecord | None,
    ) -> list[AttributionCandidate]:
        candidates: list[AttributionCandidate] = []
        span_ids = [str(x) for x in bundle.metadata.get("span_ids", [])]

        # 1a. Judge / Evaluator failures & infra provider faults (429, 404, timeout)
        if eval_record is not None:
            for r in eval_record.results:
                expl_low = r.explanation.lower()
                rc = (r.reason_code or "").upper()
                if r.not_evaluatable or "NOT_EVALUATABLE" in rc:
                    candidates.append(
                        AttributionCandidate(
                            cause="JUDGE",
                            confidence=0.92,
                            evidence_pointers=[f"verifier:{r.verifier_id}"],
                            method="deterministic",
                            rationale=f"Verifier '{r.verifier_id}' not_evaluatable: {r.explanation}",
                        )
                    )
                if r.errored or r.timed_out:
                    if any(tok in expl_low for tok in ("429", "404", "503", "timeout", "circuitopen", "circuit_open", "rate limit", "rate_limit")):
                        candidates.append(
                            AttributionCandidate(
                                cause="ENVIRONMENT",
                                confidence=0.95,
                                evidence_pointers=[f"verifier:{r.verifier_id}"],
                                method="deterministic",
                                rationale=f"Provider/infrastructure failure in '{r.verifier_id}': {r.explanation}",
                            )
                        )
                    else:
                        candidates.append(
                            AttributionCandidate(
                                cause="JUDGE",
                                confidence=0.90,
                                evidence_pointers=[f"verifier:{r.verifier_id}"],
                                method="deterministic",
                                rationale=f"Evaluator/judge runtime error in '{r.verifier_id}': {r.explanation}",
                            )
                        )
                elif not r.passed and r.verifier_id in {"recency_conflict", "retrieval_efficiency"}:
                    candidates.append(
                        AttributionCandidate(
                            cause="RETRIEVAL",
                            confidence=0.86,
                            evidence_pointers=[f"verifier:{r.verifier_id}"],
                            method="deterministic",
                            rationale=f"Retrieval/freshness verifier '{r.verifier_id}' failed: {r.explanation}",
                        )
                    )
                elif not r.passed and any(tok in expl_low for tok in ("deprecated", "stale", "missing chunk", "empty retrieval", "no documents")):
                    candidates.append(
                        AttributionCandidate(
                            cause="RETRIEVAL",
                            confidence=0.85,
                            evidence_pointers=[f"verifier:{r.verifier_id}"],
                            method="deterministic",
                            rationale=f"Explanation indicates retrieval deficiency: {r.explanation}",
                        )
                    )

        # 1b. Tool errors & invalid parameters
        for tc in bundle.tool_calls:
            if tc.error:
                err_low = tc.error.lower()
                if any(tok in err_low for tok in ("429", "503", "timeout", "connection", "rate limit")):
                    candidates.append(
                        AttributionCandidate(
                            cause="ENVIRONMENT",
                            confidence=0.94,
                            evidence_pointers=[f"tool:{tc.tool_name}", *span_ids[:1]],
                            method="deterministic",
                            rationale=f"Transient infra failure calling '{tc.tool_name}': {tc.error}",
                        )
                    )
                else:
                    candidates.append(
                        AttributionCandidate(
                            cause="TOOL",
                            confidence=0.90,
                            evidence_pointers=[f"tool:{tc.tool_name}", *span_ids[:1]],
                            method="deterministic",
                            rationale=f"Tool '{tc.tool_name}' errored: {tc.error}",
                        )
                    )
            elif tc.blocked and tc.reason_code in {"MISSING_PARAM", "UNKNOWN_TOOL"}:
                candidates.append(
                    AttributionCandidate(
                        cause="TOOL",
                        confidence=0.88,
                        evidence_pointers=[f"tool:{tc.tool_name}"],
                        method="deterministic",
                        rationale=f"Hook 1 blocked '{tc.tool_name}' ({tc.reason_code}).",
                    )
                )

        # 1c. Retrieval artifacts empty or stale
        if "retrieved_chunks" in bundle.domain_artifacts:
            chunks = bundle.domain_artifacts.get("retrieved_chunks")
            if isinstance(chunks, list) and len(chunks) == 0:
                candidates.append(
                    AttributionCandidate(
                        cause="RETRIEVAL",
                        confidence=0.88,
                        evidence_pointers=["artifact:retrieved_chunks"],
                        method="deterministic",
                        rationale="Retrieved chunks artifact is empty.",
                    )
                )
            elif isinstance(chunks, list) and all(
                isinstance(c, dict) and str(c.get("status", "")).upper() == "DEPRECATED"
                for c in chunks
                if isinstance(c, dict)
            ) and any(isinstance(c, dict) and "status" in c for c in chunks):
                candidates.append(
                    AttributionCandidate(
                        cause="RETRIEVAL",
                        confidence=0.89,
                        evidence_pointers=["artifact:retrieved_chunks"],
                        method="deterministic",
                        rationale="All retrieved chunks are marked DEPRECATED.",
                    )
                )

        # 1d. Spec / ambiguous expected values indicator
        if eval_record is not None and any(
            "ambiguous task" in r.explanation.lower() or "bad spec" in r.explanation.lower()
            for r in eval_record.results
        ):
            candidates.append(
                AttributionCandidate(
                    cause="SPEC",
                    confidence=0.85,
                    evidence_pointers=["eval_explanation"],
                    method="deterministic",
                    rationale="Evaluator explanation indicates ambiguous task or invalid expectation.",
                )
            )

        return _rank_dedup(candidates)

    async def _layer2_counterfactual(
        self,
        bundle: ExecutionBundle,
        agent_bundle: AgentBundle | None,
        *,
        counterfactual_runner: Callable[
            [ExecutionBundle, dict[str, Any]], Awaitable[bool]
        ]
        | None,
        gold_overrides: dict[str, Any] | None,
        remaining_replay_budget: int = 3,
        max_replay_cost_usd: float = 1.0,
        spent_cost_usd: float = 0.0,
    ) -> tuple[list[AttributionCandidate], bool]:
        """Layer 2: replay with gold context/stubbed tool under budget; sets budget_exceeded flag."""
        if counterfactual_runner is None or not gold_overrides:
            return [], False
        if remaining_replay_budget <= 0 or spent_cost_usd >= max_replay_cost_usd:
            return [], True
        try:
            fixed = await counterfactual_runner(bundle, gold_overrides)
        except Exception:  # noqa: BLE001
            return [], False
        if not fixed:
            return [], False
        target_cause: AttributionCause = (
            "TOOL" if "stubbed_tool_output" in gold_overrides else "RETRIEVAL"
        )
        return [
            AttributionCandidate(
                cause=target_cause,
                confidence=0.93,
                evidence_pointers=[f"counterfactual:{k}" for k in sorted(gold_overrides.keys())],
                method="counterfactual",
                rationale=(
                    f"Counterfactual replay with {sorted(gold_overrides.keys())} turned failure "
                    f"into pass -> attributed to {target_cause}."
                ),
            )
        ], False

    async def _layer3_llm_classifier(
        self,
        bundle: ExecutionBundle,
        eval_record: EvaluationRecord | None,
        agent_bundle: AgentBundle,
    ) -> list[AttributionCandidate]:
        """Layer 3: LLM classifier from a family distinct from BOTH generator and judges (R2.2)."""
        routing = agent_bundle.manifest.model_routing
        attr_model = routing.attribution_model
        if self.llm_gateway is None or not attr_model:
            return []
        assert_attribution_isolation(
            generator_model=routing.generator_model,
            judge_models=[routing.fast_judge_model, routing.cross_model_judge_model],
            attribution_model=attr_model,
            enforce=routing.enforce_cross_model_isolation,
        )
        payload = {
            "taxonomy": list(TAXONOMY_V1),
            "trace_id": bundle.trace_id,
            "task_input": bundle.task_input[:500],
            "output": bundle.output[:500],
            "tool_calls": [
                {"tool": tc.tool_name, "error": tc.error, "blocked": tc.blocked}
                for tc in bundle.tool_calls
            ],
            "failed_verifiers": [
                {"id": r.verifier_id, "score": r.score, "explanation": r.explanation[:300]}
                for r in (eval_record.results if eval_record else [])
                if not r.passed and not r.skipped
            ],
        }
        resp = await self.llm_gateway.acomplete(
            model_spec=attr_model,
            system_prompt=(
                "Classify root cause strictly from taxonomy labels and return JSON: "
                '{"cause": "<LABEL>", "confidence": 0.0-1.0, "evidence_pointers": ["..."], "rationale": "..."}'
            ),
            user_prompt=json.dumps(payload, indent=2),
            temperature=0.0,
            max_output_tokens=300,
            json_mode=True,
        )
        parsed = json.loads(resp.text)
        raw_cause = str(parsed.get("cause", "")).upper()
        if raw_cause not in TAXONOMY_V1:
            raise AttributionValidationError(
                f"LLM attribution returned out-of-taxonomy cause '{raw_cause}'."
            )
        cause: AttributionCause = raw_cause  # type: ignore[assignment]
        conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.6))))
        ptrs = [str(p) for p in parsed.get("evidence_pointers", [])]
        allowed_ptrs = (
            {str(x) for x in bundle.metadata.get("span_ids", [])}
            | {f"span:{x}" for x in bundle.metadata.get("span_ids", [])}
            | {f"tool:{tc.tool_name}" for tc in bundle.tool_calls}
            | {f"verifier:{r.verifier_id}" for r in (eval_record.results if eval_record else [])}
            | {f"artifact:{k}" for k in bundle.domain_artifacts}
        )
        for ptr in ptrs:
            if ptr not in allowed_ptrs:
                raise AttributionValidationError(
                    f"LLM attribution cited hallucinated/missing evidence pointer '{ptr}'."
                )
        return [
            AttributionCandidate(
                cause=cause,
                confidence=round(conf, 4),
                evidence_pointers=ptrs,
                method="llm",
                rationale=str(parsed.get("rationale", "LLM classifier attribution")),
            )
        ]

    async def attribute_failure(
        self,
        bundle: ExecutionBundle,
        *,
        eval_record: EvaluationRecord | None = None,
        agent_bundle: AgentBundle | None = None,
        unverified_verifier_ids: set[str] | None = None,
        judge_disagreement_rate: float = 0.0,
        disagreement_history: list[str] | None = None,
        blocked_automation_classes: set[str] | None = None,
        counterfactual_runner: Callable[[ExecutionBundle, dict[str, Any]], Awaitable[bool]] | None = None,
        gold_overrides: dict[str, Any] | None = None,
        replay_budget: int = 3,
        max_replay_cost_usd: float = 1.0,
        spent_replay_cost_usd: float = 0.0,
        persist: bool = True,
    ) -> AttributionRecord:
        """Run layered WS2 attribution with calibration & precision gating (R2.1–R2.6)."""
        all_candidates = self._layer1_deterministic(bundle, eval_record)
        budget_exceeded = False

        # Counterfactual overrides heuristic/LLM retrieval classification when conclusive
        if not all_candidates or counterfactual_runner is not None:
            cf_candidates, budget_exceeded = await self._layer2_counterfactual(
                bundle,
                agent_bundle,
                counterfactual_runner=counterfactual_runner,
                gold_overrides=gold_overrides,
                remaining_replay_budget=replay_budget,
                max_replay_cost_usd=max_replay_cost_usd,
                spent_cost_usd=spent_replay_cost_usd,
            )
            if cf_candidates:
                all_candidates = _rank_dedup([*cf_candidates, *all_candidates])

        if not all_candidates and agent_bundle is not None:
            llm_cands = await self._layer3_llm_classifier(bundle, eval_record, agent_bundle)
            all_candidates = _rank_dedup([*all_candidates, *llm_cands])

        # Calibration reliability check (R2.3)
        discount_applied = False
        cited_history: list[str] = list(disagreement_history or [])
        failed_vids = {
            r.verifier_id
            for r in (eval_record.results if eval_record else [])
            if not r.passed and not r.skipped
        }
        has_unverified_judge = bool(
            (unverified_verifier_ids or set()) & failed_vids
        ) or judge_disagreement_rate > 0.25 or bool(cited_history)

        if has_unverified_judge:
            discount_applied = True
            adjusted: list[AttributionCandidate] = []
            for c in all_candidates:
                if c.cause in {"INSTRUCTION", "RETRIEVAL", "TOOL", "MODEL"}:
                    adjusted.append(
                        c.model_copy(
                            update={
                                "confidence": round(min(0.60, c.confidence * 0.55), 4),
                                "rationale": f"{c.rationale} [Confidence lowered: target judge unverified/disagreement]",
                            }
                        )
                    )
                else:
                    adjusted.append(c)
            if not cited_history and judge_disagreement_rate > 0.25:
                for vid in sorted(failed_vids) or ["judge"]:
                    cited_history.append(f"calibration_disagreement:{vid}:rate={judge_disagreement_rate:.2f}")
            judge_ptrs = [f"unverified_judge:{','.join(sorted(failed_vids)) or 'disagreement'}"] + [
                f"calibration_disagreement:{h}" if not h.startswith("calibration_disagreement:") else h
                for h in cited_history
            ]
            adjusted.append(
                AttributionCandidate(
                    cause="JUDGE",
                    confidence=0.72,
                    evidence_pointers=judge_ptrs,
                    method="deterministic",
                    rationale=(
                        "Target verifier is unverified or shows historical human disagreement "
                        f"({', '.join(cited_history) or 'unverified'}); review JUDGE first."
                    ),
                )
            )
            all_candidates = _rank_dedup(adjusted)

        if not all_candidates:
            all_candidates = [
                AttributionCandidate(
                    cause="INSTRUCTION",
                    confidence=0.55,
                    evidence_pointers=["output:default_agent_failure"],
                    method="deterministic",
                    rationale="Failing output without infra/tool/judge error markers.",
                )
            ]

        primary = all_candidates[0]
        excluded = primary.cause in ATTRIBUTABLE_NON_AGENT_CAUSES
        class_blocked = bool(blocked_automation_classes and primary.cause in blocked_automation_classes)

        rec = AttributionRecord(
            tenant_id=bundle.tenant_id,
            trace_id=bundle.trace_id,
            session_id=bundle.session_id,
            turn_index=bundle.turn_index,
            agent_id=bundle.agent_id,
            agent_version=bundle.agent_version,
            primary_cause=primary.cause,
            confidence=primary.confidence,
            candidates=all_candidates,
            method_used=primary.method,
            excluded_from_fixer=excluded or class_blocked,
            excluded_from_reward=excluded,
            human_triage_required=class_blocked or primary.cause == "UNKNOWN" or discount_applied,
            judge_unverified_discount_applied=discount_applied,
            budget_exceeded=budget_exceeded,
            disagreement_history_cited=cited_history,
        )
        if persist and self.attribution_store is not None:
            self.attribution_store.save(rec)
        return rec

    def record_human_override(
        self,
        trace_id: str,
        *,
        tenant_id: str = "default",
        cause: AttributionCause,
        actor_id: str,
        rationale: str,
        agent_id: str = "unknown",
        agent_version: str = "v1",
        trace_store: TraceStore | None = None,
    ) -> AttributionRecord:
        """Layer 4: Record human analyst attribution override (R2.2)."""
        existing = self.attribution_store.get(trace_id, tenant_id=tenant_id) if self.attribution_store else None
        cand = AttributionCandidate(
            cause=cause,
            confidence=1.0,
            evidence_pointers=[f"human_override:{actor_id}"],
            method="human",
            rationale=rationale,
        )
        rec = AttributionRecord(
            tenant_id=tenant_id,
            trace_id=trace_id,
            agent_id=existing.agent_id if existing else agent_id,
            agent_version=existing.agent_version if existing else agent_version,
            primary_cause=cause,
            confidence=1.0,
            candidates=_rank_dedup([cand, *(existing.candidates if existing else [])]),
            method_used="human",
            excluded_from_fixer=cause in ATTRIBUTABLE_NON_AGENT_CAUSES,
            excluded_from_reward=cause in ATTRIBUTABLE_NON_AGENT_CAUSES,
            human_triage_required=False,
            actor_id=actor_id,
        )
        if self.attribution_store is not None:
            self.attribution_store.save(rec)
        if trace_store is not None:
            trace_store.log_audit_event(
                "attribution_human_override",
                {
                    "tenant_id": tenant_id,
                    "trace_id": trace_id,
                    "cause": cause,
                    "actor_id": actor_id,
                    "rationale": rationale,
                },
            )
        return rec


# ---------------------------------------------------------------------------
# Routing, Exclusion, Counterfactual Adapter Helper & Quality Metrics (R2.4–R2.6)
# ---------------------------------------------------------------------------


def make_adapter_counterfactual_runner(
    *,
    adapter_factory: Any,
    agent_bundle: AgentBundle,
    evaluate_fn: Any,
) -> Callable[[ExecutionBundle, dict[str, Any]], Awaitable[bool]]:
    """Build Layer 2 counterfactual runner using an EnvironmentAdapter (budget-bounded)."""

    async def _run(bundle: ExecutionBundle, overrides: dict[str, Any]) -> bool:
        adapter: EnvironmentAdapter = adapter_factory()
        await adapter.asetup({"task_input": bundle.task_input, **overrides})
        try:
            tools = await adapter.aget_tools()
            task = BenchmarkTask(
                id=bundle.task_id or bundle.trace_id,
                query=bundle.task_input,
                category="counterfactual",
                metadata=dict(overrides),
            )
            return bool(await evaluate_fn(agent_bundle, task, tools))
        finally:
            await adapter.ateardown()

    return _run


def filter_attributions_for_fixer_and_stats(
    records: list[AttributionRecord],
) -> dict[str, Any]:
    """Exclude ENVIRONMENT/JUDGE/SPEC from Fixer & agent-penalizing reward stats (R2.5)."""
    eligible_for_fixer: list[AttributionRecord] = []
    excluded_counts: dict[str, int] = {}
    routing_buckets: dict[str, list[str]] = {}

    for rec in records:
        route = ROUTING_TARGET_BY_CAUSE[rec.primary_cause]
        routing_buckets.setdefault(route, []).append(rec.trace_id)
        if rec.excluded_from_fixer:
            excluded_counts[rec.primary_cause] = excluded_counts.get(rec.primary_cause, 0) + 1
        else:
            eligible_for_fixer.append(rec)

    return {
        "eligible_for_fixer": eligible_for_fixer,
        "excluded_non_agent_counts": excluded_counts,
        "routing_buckets": routing_buckets,
    }


def evaluate_attribution_quality(
    predictions: list[tuple[str, AttributionCause]],
    gold_labels: dict[str, AttributionCause],
    *,
    precision_threshold: float = 0.80,
) -> AttributionQualityReport:
    """Measure per-class precision & recall against labeled failures (R2.6)."""
    pred_map = dict(predictions)
    tp: dict[AttributionCause, int] = {c: 0 for c in TAXONOMY_V1}
    fp: dict[AttributionCause, int] = {c: 0 for c in TAXONOMY_V1}
    fn: dict[AttributionCause, int] = {c: 0 for c in TAXONOMY_V1}

    for tid, gold in gold_labels.items():
        pred = pred_map.get(tid, "UNKNOWN")
        if pred == gold:
            tp[gold] += 1
        else:
            fp[pred] += 1
            fn[gold] += 1

    per_class: dict[str, ClassPrecisionRecall] = {}
    blocked: list[str] = []
    for cause in TAXONOMY_V1:
        support = tp[cause] + fn[cause]
        predicted = tp[cause] + fp[cause]
        if support == 0 and predicted == 0:
            continue
        prec = round(tp[cause] / float(predicted), 4) if predicted > 0 else 0.0
        rec_score = round(tp[cause] / float(support), 4) if support > 0 else 0.0
        meets = prec >= precision_threshold if predicted > 0 else False
        if not meets:
            blocked.append(cause)
        per_class[cause] = ClassPrecisionRecall(
            cause=cause,
            tp=tp[cause],
            fp=fp[cause],
            fn=fn[cause],
            precision=prec,
            recall=rec_score,
            meets_automation_threshold=meets,
        )

    return AttributionQualityReport(
        total_labeled=len(gold_labels),
        precision_threshold=precision_threshold,
        per_class=per_class,
        blocked_classes_for_automation=sorted(blocked),
    )


class AttributionStore:
    """Thread-safe SQLite store persisting per-trace WS2 `AttributionRecord`s."""

    def __init__(self, store_dir: Path | str) -> None:
        root = Path(store_dir)
        root.mkdir(parents=True, exist_ok=True)
        self.db_path = root / "attributions.db"
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=15000")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS attributions (
                    tenant_id TEXT NOT NULL,
                    trace_id TEXT NOT NULL,
                    primary_cause TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    excluded_from_fixer INTEGER NOT NULL,
                    excluded_from_reward INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, trace_id)
                )
                """
            )
            conn.commit()

    def save(self, record: AttributionRecord) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO attributions (
                    tenant_id, trace_id, primary_cause, confidence,
                    excluded_from_fixer, excluded_from_reward, created_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, trace_id) DO UPDATE SET
                    primary_cause = excluded.primary_cause,
                    confidence = excluded.confidence,
                    excluded_from_fixer = excluded.excluded_from_fixer,
                    excluded_from_reward = excluded.excluded_from_reward,
                    created_at = excluded.created_at,
                    payload_json = excluded.payload_json
                """,
                (
                    record.tenant_id,
                    record.trace_id,
                    record.primary_cause,
                    record.confidence,
                    int(record.excluded_from_fixer),
                    int(record.excluded_from_reward),
                    record.created_at,
                    record.model_dump_json(),
                ),
            )
            conn.commit()

    def get(self, trace_id: str, *, tenant_id: str = "default") -> AttributionRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM attributions WHERE tenant_id = ? AND trace_id = ?",
                (tenant_id, trace_id),
            ).fetchone()
        return AttributionRecord.model_validate_json(row["payload_json"]) if row else None

    def list(self, *, tenant_id: str = "default", limit: int = 100) -> list[AttributionRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM attributions WHERE tenant_id = ? "
                "ORDER BY created_at DESC LIMIT ?",
                (tenant_id, limit),
            ).fetchall()
        return [AttributionRecord.model_validate_json(r["payload_json"]) for r in rows]


def format_attribution_summary_markdown(records: list[AttributionRecord]) -> str:
    """Format attribution breakdown (counts, excluded causes, confidence distribution) for audit_report.md (R2.7)."""
    if not records:
        return "## Fault Attribution Summary (WS2)\n- No attributed failures.\n"
    by_cause: dict[str, int] = {}
    excluded_causes: dict[str, int] = {}
    confs = sorted(r.confidence for r in records)
    for r in records:
        by_cause[r.primary_cause] = by_cause.get(r.primary_cause, 0) + 1
        if r.excluded_from_fixer:
            excluded_causes[r.primary_cause] = excluded_causes.get(r.primary_cause, 0) + 1
    mid = confs[len(confs) // 2]
    lines = [
        "## Fault Attribution Summary (WS2)",
        f"- Total attributed failures: {len(records)}",
        f"- Primary cause counts: {json.dumps(by_cause, sort_keys=True)}",
        f"- Excluded non-agent/blocked failures: {json.dumps(excluded_causes, sort_keys=True)}",
        f"- Confidence distribution: min={confs[0]:.2f}, median={mid:.2f}, max={confs[-1]:.2f}",
    ]
    return "\n".join(lines) + "\n"


__all__ = [
    "ROUTING_TARGET_BY_CAUSE",
    "TAXONOMY_V1",
    "AttributionQualityReport",
    "AttributionStore",
    "AttributionValidationError",
    "ClassPrecisionRecall",
    "FaultAttributionEngine",
    "evaluate_attribution_quality",
    "filter_attributions_for_fixer_and_stats",
    "format_attribution_summary_markdown",
    "make_adapter_counterfactual_runner",
    "validate_evidence_pointers",
]
