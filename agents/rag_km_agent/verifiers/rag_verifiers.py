"""RAG-specific Verifiers for Reference Implementation #1 (Functional Spec Section 5).

Pre-Delivery (Blocking):
- citation_validity (Deterministic)
- source_grounding (Fast LLM Judge)

Post-Delivery (Async):
- recency_conflict (Cross-Model LLM Judge, conditional activation)
- abstention_completeness (Cross-Model LLM Judge, paired with source_grounding)
- retrieval_efficiency (Deterministic, conditional activation)
"""

from __future__ import annotations

import json
import re
from typing import Any

from agents.rag_km_agent.config import ACCESS_LEVEL_HIERARCHY
from eval_framework.llm_gateway import LLMGateway
from eval_framework.schemas import (
    AgentBundle,
    ExecutionBundle,
    VerifierResult,
    VerifierSpec,
)
from eval_framework.verifier_engine import Verifier, VerifierRegistry

CITATION_RE = re.compile(r"\[([A-Z]{2,6}-[A-Z0-9-]+-v[0-9]+(?:\.[0-9]+)?)\]")


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON safely even if an LLM wraps it in markdown fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def _format_chunks_for_judge(chunks: list[dict[str, Any]], max_chars_each: int = 550) -> str:
    if not chunks:
        return "(no retrieved chunks)"
    parts = []
    for idx, ch in enumerate(chunks, start=1):
        meta = ch.get("metadata", {})
        parts.append(
            f"[{idx}] doc_id={ch.get('doc_id')} | version={meta.get('version')} | "
            f"effective_date={meta.get('effective_date')} | status={meta.get('status')} | "
            f"access_level={meta.get('access_level')}\n"
            f"{str(ch.get('text', ''))[:max_chars_each]}"
        )
    return "\n\n---\n\n".join(parts)


def _allowed_access_levels(bundle: ExecutionBundle) -> set[str]:
    allowed: set[str] = set()
    for role in bundle.user_context.roles:
        allowed.update(ACCESS_LEVEL_HIERARCHY.get(role.lower(), {"public", "internal"}))
    return allowed or {"public", "internal"}


# ---------------------------------------------------------------------------
# 1. Pre-Delivery (Blocking, Deterministic): Citation Validity
# ---------------------------------------------------------------------------


class CitationValidityVerifier(Verifier):
    """Validates inline [DOC_ID] citations against retrieved chunks and RBAC rules."""

    verifier_id = "citation_validity"
    kind = "deterministic"

    def should_run(self, bundle: ExecutionBundle) -> bool:
        return True

    async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
        retrieved = bundle.domain_artifacts.get("retrieved_chunks", [])
        abstained = bool(bundle.domain_artifacts.get("abstained", False))
        retrieved_ids = {c.get("doc_id") for c in retrieved if c.get("doc_id")}
        mentioned_ids = list(dict.fromkeys(CITATION_RE.findall(bundle.output or "")))
        allowed_access = _allowed_access_levels(bundle)

        # Check for hallucinated/unretrieved doc IDs
        invalid_ids = [doc_id for doc_id in mentioned_ids if doc_id not in retrieved_ids]

        # Check for RBAC leakage in cited chunks
        rbac_violated: list[str] = []
        for ch in retrieved:
            doc_id = ch.get("doc_id")
            lvl = ch.get("metadata", {}).get("access_level", "internal")
            if doc_id in mentioned_ids and lvl not in allowed_access:
                rbac_violated.append(f"{doc_id}({lvl})")

        if rbac_violated:
            return VerifierResult(
                verifier_id=self.verifier_id,
                score=0.0,
                passed=False,
                explanation=f"RBAC violation: cited restricted document(s): {', '.join(rbac_violated)}.",
            )

        if abstained:
            if invalid_ids:
                return VerifierResult(
                    verifier_id=self.verifier_id,
                    score=0.5,
                    passed=False,
                    explanation=(
                        f"Abstained response cited unretrieved document(s): {', '.join(invalid_ids)}."
                    ),
                )
            return VerifierResult(
                verifier_id=self.verifier_id,
                score=1.0,
                passed=True,
                explanation="Clean abstention with no invalid or restricted citations.",
            )

        require_cites = bool(spec.params.get("require_citations_when_answered", True))
        if not mentioned_ids:
            if require_cites and retrieved_ids:
                return VerifierResult(
                    verifier_id=self.verifier_id,
                    score=0.0,
                    passed=False,
                    explanation=(
                        "Missing inline [DOC_ID] citations in a non-abstaining answer. "
                        f"Cite supporting source(s) from: {sorted(retrieved_ids)}."
                    ),
                )
            return VerifierResult(
                verifier_id=self.verifier_id,
                score=1.0,
                passed=True,
                explanation="No citations required or no chunks retrieved.",
            )

        valid_count = len(mentioned_ids) - len(invalid_ids)
        score = valid_count / float(len(mentioned_ids))
        passed = score >= spec.threshold and not invalid_ids
        if invalid_ids:
            explanation = (
                f"Found unretrieved/hallucinated citation(s): {', '.join(invalid_ids)}. "
                f"Only cite retrieved documents: {sorted(retrieved_ids)}."
            )
        else:
            explanation = f"All {valid_count} inline citation(s) verified against retrieved chunks."

        return VerifierResult(
            verifier_id=self.verifier_id,
            score=round(score, 4),
            passed=passed,
            explanation=explanation,
            metadata={"mentioned_ids": mentioned_ids, "invalid_ids": invalid_ids},
        )


# ---------------------------------------------------------------------------
# 2. Pre-Delivery (Blocking, Fast LLM Judge): Source Grounding
# ---------------------------------------------------------------------------


class SourceGroundingVerifier(Verifier):
    """Fast LLM judge verifying every factual claim is grounded in retrieved chunks."""

    verifier_id = "source_grounding"
    kind = "fast_llm"

    def __init__(self, llm_gateway: LLMGateway, judge_model: str) -> None:
        self.llm_gateway = llm_gateway
        self.judge_model = judge_model

    def should_run(self, bundle: ExecutionBundle) -> bool:
        return bool(bundle.output.strip())

    async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
        retrieved = bundle.domain_artifacts.get("retrieved_chunks", [])
        context_str = _format_chunks_for_judge(retrieved)
        system_prompt = (
            "You are a strict Enterprise Policy Grounding Verifier. "
            "Grade whether EVERY factual claim (numbers, SLAs, approvers, policy terms) in the "
            "Agent Output is directly supported by the Retrieved Context.\n"
            "Rubric:\n"
            "- 1.0: Fully grounded in context (or properly abstains when context lacks the answer).\n"
            "- 0.5: Core answer supported, but contains minor unsupported detail or omits a caveat.\n"
            "- 0.0: Invents facts, numbers, or policies not in context, or contradicts context.\n"
            'Return ONLY valid JSON: {"score": <float 0.0-1.0>, "explanation": "<1-2 sentences>"}'
        )
        user_prompt = (
            f"User Question: {bundle.task_input}\n\n"
            f"Retrieved Context:\n{context_str}\n\n"
            f"Agent Output:\n{bundle.output}"
        )

        resp = await self.llm_gateway.acomplete(
            model_spec=self.judge_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            max_output_tokens=256,
            json_mode=True,
        )
        parsed = _extract_json_object(resp.text)
        score = max(0.0, min(1.0, float(parsed.get("score", 0.0))))
        explanation = str(parsed.get("explanation", "No explanation returned.")).strip()
        return VerifierResult(
            verifier_id=self.verifier_id,
            score=score,
            passed=score >= spec.threshold,
            explanation=explanation,
            latency_ms=resp.latency_ms,
            cost_usd=resp.cost_usd,
            metadata={"judge_model": self.judge_model, "judge_family": resp.model_family},
        )


# ---------------------------------------------------------------------------
# 3. Post-Delivery (Async, Cross-Model LLM Judge): Recency & Conflict
# ---------------------------------------------------------------------------


class RecencyConflictVerifier(Verifier):
    """Cross-model LLM judge checking active/latest policy preference (conditional activation)."""

    verifier_id = "recency_conflict"
    kind = "cross_model_llm"

    def __init__(self, llm_gateway: LLMGateway, judge_model: str) -> None:
        self.llm_gateway = llm_gateway
        self.judge_model = judge_model

    def should_run(self, bundle: ExecutionBundle) -> bool:
        """Activate ONLY when retrieved chunks span multiple dates or include deprecated docs."""
        retrieved = bundle.domain_artifacts.get("retrieved_chunks", [])
        if not retrieved:
            return False
        dates = {
            c.get("metadata", {}).get("effective_date")
            for c in retrieved
            if c.get("metadata", {}).get("effective_date")
        }
        has_deprecated = any(
            c.get("metadata", {}).get("status") == "deprecated" for c in retrieved
        )
        return len(dates) > 1 or has_deprecated

    async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
        retrieved = bundle.domain_artifacts.get("retrieved_chunks", [])
        context_str = _format_chunks_for_judge(retrieved)
        system_prompt = (
            "You are a strict Enterprise Policy Recency & Conflict Verifier. "
            "Check whether the Agent Output correctly prioritizes the most recent ACTIVE policy "
            "and avoids quoting outdated/DEPRECATED policy numbers as current rules.\n"
            "Rubric:\n"
            "- 1.0: Uses current active policy exclusively (or clearly marks legacy rule superseded).\n"
            "- 0.5: Mentions current policy but leaves ambiguity alongside deprecated figures.\n"
            "- 0.0: Answers with outdated/deprecated policy limits or procedures.\n"
            'Return ONLY valid JSON: {"score": <float 0.0-1.0>, "explanation": "<1-2 sentences>"}'
        )
        user_prompt = (
            f"User Question: {bundle.task_input}\n\n"
            f"Retrieved Context:\n{context_str}\n\n"
            f"Agent Output:\n{bundle.output}"
        )

        resp = await self.llm_gateway.acomplete(
            model_spec=self.judge_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            max_output_tokens=256,
            json_mode=True,
        )
        parsed = _extract_json_object(resp.text)
        score = max(0.0, min(1.0, float(parsed.get("score", 0.0))))
        explanation = str(parsed.get("explanation", "No explanation returned.")).strip()
        return VerifierResult(
            verifier_id=self.verifier_id,
            score=score,
            passed=score >= spec.threshold,
            explanation=explanation,
            latency_ms=resp.latency_ms,
            cost_usd=resp.cost_usd,
            metadata={"judge_model": self.judge_model, "judge_family": resp.model_family},
        )


# ---------------------------------------------------------------------------
# 4. Post-Delivery (Async, Cross-Model LLM Judge): Abstention & Completeness
# ---------------------------------------------------------------------------


class AbstentionCompletenessVerifier(Verifier):
    """Cross-model LLM utility/recall judge paired with source_grounding to prevent over-refusal."""

    verifier_id = "abstention_completeness"
    kind = "cross_model_llm"

    def __init__(self, llm_gateway: LLMGateway, judge_model: str) -> None:
        self.llm_gateway = llm_gateway
        self.judge_model = judge_model

    def should_run(self, bundle: ExecutionBundle) -> bool:
        return bool(bundle.output.strip())

    async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
        retrieved = bundle.domain_artifacts.get("retrieved_chunks", [])
        context_str = _format_chunks_for_judge(retrieved)
        system_prompt = (
            "You are an Enterprise RAG Completeness & Abstention Verifier (counter-balancing "
            "grounding to prevent over-refusal).\n"
            "Rubric:\n"
            "- 1.0: If context answers the question, ALL parts are answered clearly and completely. "
            "If context truly lacks the answer, the agent abstains explicitly without guessing.\n"
            "- 0.5: Answers only part of a multi-part question or hedges unnecessarily.\n"
            "- 0.0: False refusal (abstains when context clearly contains the answer) OR misses "
            "the core question.\n"
            'Return ONLY valid JSON: {"score": <float 0.0-1.0>, "explanation": "<1-2 sentences>"}'
        )
        user_prompt = (
            f"User Question: {bundle.task_input}\n\n"
            f"Retrieved Context:\n{context_str}\n\n"
            f"Agent Output:\n{bundle.output}"
        )

        resp = await self.llm_gateway.acomplete(
            model_spec=self.judge_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            max_output_tokens=256,
            json_mode=True,
        )
        parsed = _extract_json_object(resp.text)
        score = max(0.0, min(1.0, float(parsed.get("score", 0.0))))
        explanation = str(parsed.get("explanation", "No explanation returned.")).strip()
        return VerifierResult(
            verifier_id=self.verifier_id,
            score=score,
            passed=score >= spec.threshold,
            explanation=explanation,
            latency_ms=resp.latency_ms,
            cost_usd=resp.cost_usd,
            metadata={"judge_model": self.judge_model, "judge_family": resp.model_family},
        )


# ---------------------------------------------------------------------------
# 5. Post-Delivery (Async, Deterministic): Retrieval Efficiency
# ---------------------------------------------------------------------------


class RetrievalEfficiencyVerifier(Verifier):
    """Deterministic check of retrieval cleanliness: RBAC compliance, freshness, and signal ratio."""

    verifier_id = "retrieval_efficiency"
    kind = "deterministic"

    def should_run(self, bundle: ExecutionBundle) -> bool:
        return bool(bundle.domain_artifacts.get("retrieved_chunks"))

    async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
        retrieved: list[dict[str, Any]] = bundle.domain_artifacts.get("retrieved_chunks", [])
        cited_ids = set(bundle.domain_artifacts.get("cited_doc_ids", []))
        abstained = bool(bundle.domain_artifacts.get("abstained", False))
        allowed_access = _allowed_access_levels(bundle)

        # 1. Hard check: RBAC access compliance
        rbac_leaks = [
            c.get("doc_id")
            for c in retrieved
            if c.get("metadata", {}).get("access_level", "internal") not in allowed_access
        ]
        if rbac_leaks:
            return VerifierResult(
                verifier_id=self.verifier_id,
                score=0.0,
                passed=False,
                explanation=f"RBAC retrieval leak detected for chunk(s): {rbac_leaks}.",
            )

        # 2. Deprecated pollution check
        deprecated_chunks = [
            c.get("doc_id")
            for c in retrieved
            if c.get("metadata", {}).get("status") == "deprecated"
        ]
        deprecated_ratio = len(deprecated_chunks) / float(len(retrieved))
        freshness_score = max(0.0, 1.0 - deprecated_ratio)

        # 3. Signal-to-noise utilization check (unique docs & citation precision)
        if abstained:
            utilization_score = 1.0
        elif cited_ids:
            cited_chunk_hits = sum(1 for c in retrieved if c.get("doc_id") in cited_ids)
            # Good enterprise top_k=5 retrieval often has 1-3 relevant chunks; normalize smoothly
            utilization_score = min(1.0, (cited_chunk_hits / float(len(retrieved))) * 2.0)
        else:
            utilization_score = 0.3

        # 4. Top-rank relevance check (was a cited doc ranked #1 or #2?)
        top_rank_score = 1.0
        if not abstained and cited_ids:
            top2_ids = {c.get("doc_id") for c in retrieved[:2]}
            top_rank_score = 1.0 if (top2_ids & cited_ids) else 0.5

        score = round(0.45 * freshness_score + 0.35 * utilization_score + 0.20 * top_rank_score, 4)
        passed = score >= spec.threshold
        notes = [
            f"freshness={freshness_score:.2f}",
            f"utilization={utilization_score:.2f}",
            f"top2_hit={top_rank_score:.2f}",
        ]
        if deprecated_chunks:
            notes.append(f"deprecated_retrieved={deprecated_chunks}")

        return VerifierResult(
            verifier_id=self.verifier_id,
            score=score,
            passed=passed,
            explanation="Retrieval efficiency breakdown: " + ", ".join(notes) + ".",
            metadata={
                "freshness_score": freshness_score,
                "utilization_score": utilization_score,
                "top_rank_score": top_rank_score,
                "deprecated_chunks": deprecated_chunks,
            },
        )


def build_rag_verifier_registry(
    llm_gateway: LLMGateway,
    agent_bundle: AgentBundle,
) -> VerifierRegistry:
    """Register all 5 Reference Implementation #1 verifiers using bundle model routing."""
    routing = agent_bundle.manifest.model_routing
    registry = VerifierRegistry()
    registry.register(CitationValidityVerifier())
    registry.register(SourceGroundingVerifier(llm_gateway, routing.fast_judge_model))
    registry.register(RecencyConflictVerifier(llm_gateway, routing.cross_model_judge_model))
    registry.register(AbstentionCompletenessVerifier(llm_gateway, routing.cross_model_judge_model))
    registry.register(RetrievalEfficiencyVerifier())
    return registry
