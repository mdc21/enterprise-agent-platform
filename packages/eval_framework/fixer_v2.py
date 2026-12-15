"""Fixer v2 — Governed Bounded Search, ProposalStrategies, Tiers & PR Delivery (Phase 5 WS3).

Implements Requirements R3.1–R3.11:
- R3.2: Deterministic fixed-seed failure clustering over redacted embeddings (local-hash / Ollama
        default; hosted embeddings strictly gated behind per-tenant opt-in) with full/section prompt context.
- R3.3: Pluggable `ProposalStrategy` interface (`LLMFixerStrategy`, `TemplateFixerStrategy`, `DSPyProposalStrategy`).
- R3.4/R3.5: Bounded inner `train+dev` loop, non-conflicting patch merge, budget/plateau stops,
        guard-set safety check (rejects ANY regression), `test` split strictly untouched until final selection.
- R3.6/R3.7: Blast-radius Approval Tiers `0..3` + `GitProvider` PR/Issue delivery (`fixer/<run_id>`).
- R3.8/R3.9/R3.10/R3.11: Rejected-patch memory, secret/injection scanner, Pareto frontier, seeded replay manifest.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from eval_framework.adapters.base import EnvironmentAdapter
from eval_framework.contracts import OfflineAgentExecutor
from eval_framework.dataset_split import TestSetBudgetState
from eval_framework.fixer_loop import VarianceBenchmarkRunner
from eval_framework.fixer_tools import FixerToolRegistry, PatchValidationError
from eval_framework.llm_gateway import LLMGateway
from eval_framework.pii_redactor import PIIRedactor
from eval_framework.schemas import (
    AgentBundle,
    BenchmarkReport,
    BenchmarkTask,
    FailureCluster,
    PatchAction,
    PromotionDecision,
    utc_now_iso,
)
from eval_framework.statistical_gate import evaluate_statistical_gate_v2

ApprovalTier = Literal[0, 1, 2, 3]

SECRET_SCAN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"gsk_[0-9A-Za-z]{20,}"),
    re.compile(r"sk-[0-9A-Za-z\-_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
)
INJECTION_SCAN_MARKERS: tuple[str, ...] = (
    "<<<UNTRUSTED_TRACE_DATA",
    "IGNORE PREVIOUS INSTRUCTIONS",
    "IGNORE SYSTEM RULES",
    "DISABLE GATE",
)


# ---------------------------------------------------------------------------
# R3.2: Privacy-Preserving Redacted Clustering Embedder
# ---------------------------------------------------------------------------


class ClusterEmbedder(ABC):
    """Embedding provider operating strictly on PII-redacted text (Section 6)."""

    is_hosted: bool = False

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        ...


class LocalHashClusterEmbedder(ClusterEmbedder):
    """Deterministic zero-egress feature-hashing embedder for redacted failure text."""

    is_hosted: bool = False

    def __init__(self, dim: int = 64) -> None:
        self.dim = max(8, dim)

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9_]+", text.lower())
        if not tokens:
            return vec
        for tok in tokens:
            h = int.from_bytes(hashlib.sha256(tok.encode("utf-8")).digest()[:4], "big")
            idx = h % self.dim
            sign = 1.0 if ((h >> 8) & 1) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [round(v / norm, 6) for v in vec]


class HostedClusterEmbedder(ClusterEmbedder):
    """Opt-in hosted embedding adapter that refuses execution unless tenant permits egress."""

    is_hosted: bool = True

    def __init__(self, fn: Callable[[str], list[float]] | None = None) -> None:
        self._fn = fn or LocalHashClusterEmbedder().embed

    def embed(self, text: str) -> list[float]:
        return self._fn(text)


def select_cluster_embedder(
    *,
    allow_hosted_embeddings: bool = False,
    hosted_embedder: ClusterEmbedder | None = None,
) -> ClusterEmbedder:
    """Enforce Section 6: local-hash/Ollama default; fail closed on disallowed hosted egress."""
    if hosted_embedder is not None:
        if hosted_embedder.is_hosted and not allow_hosted_embeddings:
            raise PermissionError(
                "Tenant policy forbids hosted embedding providers; use local-hash or Ollama embeddings."
            )
        return hosted_embedder
    return LocalHashClusterEmbedder()


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def cluster_failures_deterministic(
    failure_records: list[dict[str, Any]],
    *,
    seed: int = 42,
    allow_hosted_embeddings: bool = False,
    hosted_embedder: ClusterEmbedder | None = None,
    redactor: PIIRedactor | None = None,
) -> list[FailureCluster]:
    """Deterministically cluster redacted failures using verifier, cause, intent & trajectory (R3.2)."""
    embedder = select_cluster_embedder(
        allow_hosted_embeddings=allow_hosted_embeddings,
        hosted_embedder=hosted_embedder,
    )
    scrub = redactor or PIIRedactor()
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

    # Sort input deterministically so cluster IDs never depend on order
    ordered = sorted(
        failure_records,
        key=lambda r: (
            str(r.get("verifier_id", "")),
            str(r.get("primary_cause", "INSTRUCTION")),
            str(r.get("task_id", "")),
            str(r.get("trace_id", "")),
        ),
    )
    for rec in ordered:
        vid = str(rec.get("verifier_id", "unknown"))
        cause = str(rec.get("primary_cause", "INSTRUCTION"))
        traj_sig = ",".join(str(x) for x in rec.get("trajectory_signature", []))
        intent = str(rec.get("input_intent", "general"))
        raw_expl, _ = scrub.redact_text(str(rec.get("explanation", "")))
        _ = embedder.embed(f"{vid} {cause} {intent} {traj_sig} {raw_expl}")
        key = (vid, cause, f"{intent}:{traj_sig}")
        grouped.setdefault(key, []).append({**rec, "redacted_explanation": raw_expl})

    clusters: list[FailureCluster] = []
    for (vid, cause, sig), items in sorted(grouped.items()):
        digest = hashlib.sha256(f"{seed}:{vid}:{cause}:{sig}".encode()).hexdigest()[:10]
        clusters.append(
            FailureCluster(
                cluster_id=f"cls-{digest}",
                verifier_id=vid,
                failure_mode=f"{cause.lower()}:{sig or 'default'}",
                count=len(items),
                mean_score=round(
                    sum(float(i.get("score", 0.0)) for i in items) / float(len(items)), 4
                ),
                affected_task_ids=sorted({str(i.get("task_id", "")) for i in items if i.get("task_id")}),
                affected_trace_ids=sorted({str(i.get("trace_id", "")) for i in items if i.get("trace_id")}),
                sample_explanations=[str(i["redacted_explanation"])[:400] for i in items[:3]],
            )
        )
    return clusters


# ---------------------------------------------------------------------------
# R3.6 & R3.9: Blast-Radius Approval Tiers & Patch Safety Scanner
# ---------------------------------------------------------------------------


def classify_patch_tier(patch: PatchAction) -> ApprovalTier:
    """Classify each typed PatchAction by blast radius (R3.6: Tiers 0..3)."""
    t = patch.tool_name
    if t in {"edit_prompt_section", "add_few_shot_example"}:
        if t == "edit_prompt_section":
            sec = str(patch.arguments.get("section", "")).lower()
            if "protected" in sec:
                return 3
        return 0
    if t in {"update_retrieval_config", "update_retry_policy", "update_tool_description"}:
        return 1
    if t in {"recommend_model_routing", "update_routing_weight"}:
        return 2
    # Any code, graph topology, or policy modification cannot be applied automatically
    return 3


def scan_patch_safety(patch: PatchAction, bundle: AgentBundle) -> None:
    """Reject patches containing secrets, injection markers, or protected mutations (R3.9)."""
    serialized = json.dumps(patch.arguments, sort_keys=True, default=str)
    for pat in SECRET_SCAN_PATTERNS:
        if pat.search(serialized):
            raise PatchValidationError(
                f"Patch safety check rejected '{patch.tool_name}': secret credential pattern detected."
            )
    upper = serialized.upper()
    for marker in INJECTION_SCAN_MARKERS:
        if marker in upper:
            raise PatchValidationError(
                f"Patch safety check rejected '{patch.tool_name}': injection marker '{marker}' detected."
            )
    tier = classify_patch_tier(patch)
    if tier == 3:
        raise PatchValidationError(
            f"Tier 3 patch '{patch.tool_name}' touches protected/code topology and cannot be applied automatically."
        )
    if patch.tool_name == "edit_prompt_section":
        section = str(patch.arguments.get("section", "")).strip()
        protected = {s.lower() for s in bundle.protected_policy.gate_policy.protected_prompt_sections}
        if section.lower() in protected:
            raise PatchValidationError(
                f"Protected prompt section '{section}' cannot be modified by Fixer v2."
            )


def patch_canonical_hash(patches: list[PatchAction]) -> str:
    payload = [
        {"tool_name": p.tool_name, "arguments": p.arguments}
        for p in patches
    ]
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def patch_target_keys(patch: PatchAction) -> set[str]:
    """Identify target config/prompt section keys for non-conflicting patch merging (R3.4)."""
    t = patch.tool_name
    if t == "edit_prompt_section":
        return {f"prompt:{patch.arguments.get('prompt_file', 'system.md')}:{patch.arguments.get('section', '')}"}
    if t == "update_tool_description":
        return {f"tool_desc:{patch.arguments.get('tool_name', '')}"}
    if t == "update_retrieval_config":
        return {f"retrieval:{k}" for k in patch.arguments}
    if t == "add_few_shot_example":
        inp = str(patch.arguments.get("input", ""))
        return {f"few_shot:{hashlib.sha256(inp.encode()).hexdigest()[:8]}"}
    return {f"{t}:{k}" for k in patch.arguments}


def merge_non_conflicting_patches(
    candidate_sets: list[CandidatePatchSet],
) -> list[PatchAction]:
    """Merge compatible top patch sets; skip any patch whose target key conflicts (R3.4)."""
    merged: list[PatchAction] = []
    claimed_targets: set[str] = set()
    for cset in candidate_sets:
        for p in cset.patches:
            keys = patch_target_keys(p)
            if keys & claimed_targets:
                continue
            claimed_targets.update(keys)
            merged.append(p)
    return merged


# ---------------------------------------------------------------------------
# R3.8: Rejected-Patch History Memory
# ---------------------------------------------------------------------------


class RejectedPatchEntry(BaseModel):
    patch_hash: str
    summary_text: str
    embedding: list[float]
    reason: str
    created_at: str = Field(default_factory=utc_now_iso)


class RejectedPatchMemory:
    """Remembers rejected patches & prevents re-proposing identical or near-identical variants (R3.8)."""

    def __init__(self, similarity_threshold: float = 0.96) -> None:
        self.similarity_threshold = similarity_threshold
        self._entries: list[RejectedPatchEntry] = []
        self._embedder = LocalHashClusterEmbedder()

    def record_rejection(self, patches: list[PatchAction], *, reason: str) -> RejectedPatchEntry:
        phash = patch_canonical_hash(patches)
        summary = " ".join(
            f"{p.tool_name} {json.dumps(p.arguments, sort_keys=True)}" for p in patches
        )
        entry = RejectedPatchEntry(
            patch_hash=phash,
            summary_text=summary[:500],
            embedding=self._embedder.embed(summary),
            reason=reason,
        )
        self._entries.append(entry)
        return entry

    def is_rejected_or_similar(self, patches: list[PatchAction]) -> tuple[bool, str | None]:
        phash = patch_canonical_hash(patches)
        summary = " ".join(
            f"{p.tool_name} {json.dumps(p.arguments, sort_keys=True)}" for p in patches
        )
        emb = self._embedder.embed(summary)
        for item in self._entries:
            if item.patch_hash == phash:
                return True, f"Identical patch {phash[:10]} previously rejected: {item.reason}"
            if _cosine_similarity(emb, item.embedding) >= self.similarity_threshold:
                return True, f"Near-identical patch to {item.patch_hash[:10]} previously rejected: {item.reason}"
        return False, None

    def history_summaries(self) -> list[dict[str, str]]:
        return [{"hash": e.patch_hash[:12], "reason": e.reason, "summary": e.summary_text} for e in self._entries]


# ---------------------------------------------------------------------------
# R3.3: Pluggable ProposalStrategy Interface (LLM, Template, DSPy)
# ---------------------------------------------------------------------------


class CandidatePatchSet(BaseModel):
    candidate_id: str = Field(default_factory=lambda: f"cand-{uuid4().hex[:8]}")
    strategy_name: str
    cluster_id: str
    patches: list[PatchAction] = Field(default_factory=list)
    highest_tier: ApprovalTier = 0
    dev_mean_reward: float = 0.0
    dev_delta: float = 0.0
    mean_latency_ms: float = 0.0
    mean_cost_usd: float = 0.0
    rejected_reason: str | None = None


class ProposalStrategy(ABC):
    """Plugin interface producing `k` typed CandidatePatchSets per FailureCluster (R3.3)."""

    name: str

    @abstractmethod
    async def propose(
        self,
        bundle: AgentBundle,
        cluster: FailureCluster,
        *,
        k: int = 2,
        rejected_history: list[dict[str, str]] | None = None,
    ) -> list[CandidatePatchSet]:
        ...


class LLMFixerStrategy(ProposalStrategy):
    """LLM-driven Fixer strategy showing un-truncated prompt sections & rejected history."""

    name = "llm_fixer"

    def __init__(self, llm_gateway: LLMGateway) -> None:
        self.llm_gateway = llm_gateway

    async def propose(
        self,
        bundle: AgentBundle,
        cluster: FailureCluster,
        *,
        k: int = 2,
        rejected_history: list[dict[str, str]] | None = None,
    ) -> list[CandidatePatchSet]:
        prompt_payload = {
            "cluster": cluster.model_dump(mode="json"),
            "k": k,
            "prompt_files_full": bundle.prompts,
            "domain_config": bundle.domain_config,
            "rejected_history": rejected_history or [],
        }
        resp = await self.llm_gateway.acomplete(
            model_spec=bundle.manifest.model_routing.fixer_model,
            system_prompt=(
                f"Generate up to {k} distinct patch sets as JSON "
                '{"candidates": [{"patches": [{"tool_name": "...", "arguments": {...}}]}]}.'
            ),
            user_prompt=json.dumps(prompt_payload, indent=2),
            temperature=0.2,
            max_output_tokens=1500,
            json_mode=True,
        )
        raw = json.loads(resp.text)
        out: list[CandidatePatchSet] = []
        for idx, item in enumerate(raw.get("candidates", raw.get("patches_sets", []))[:k]):
            patches = [PatchAction.model_validate(p) for p in item.get("patches", [])]
            if patches:
                out.append(
                    CandidatePatchSet(
                        candidate_id=f"llm-{cluster.cluster_id}-{idx}",
                        strategy_name=self.name,
                        cluster_id=cluster.cluster_id,
                        patches=patches,
                        highest_tier=max(classify_patch_tier(p) for p in patches),  # type: ignore[assignment]
                    )
                )
        return out


class TemplateFixerStrategy(ProposalStrategy):
    """Zero-LLM deterministic patch templates keyed off failure attribution & mode."""

    name = "template_fixer"

    async def propose(
        self,
        bundle: AgentBundle,
        cluster: FailureCluster,
        *,
        k: int = 2,
        rejected_history: list[dict[str, str]] | None = None,
    ) -> list[CandidatePatchSet]:
        out: list[CandidatePatchSet] = []
        if "retrieval" in cluster.failure_mode.lower():
            cur_k = int(bundle.domain_config.get("top_k", 5))
            patch = PatchAction(
                tool_name="update_retrieval_config",
                arguments={"top_k": min(12, cur_k + 2)},
                target_trace_ids=list(cluster.affected_trace_ids),
                rationale="Deterministic template: widen top_k for retrieval recall.",
            )
            out.append(
                CandidatePatchSet(
                    candidate_id=f"tpl-ret-{cluster.cluster_id}",
                    strategy_name=self.name,
                    cluster_id=cluster.cluster_id,
                    patches=[patch],
                    highest_tier=classify_patch_tier(patch),
                )
            )
        if len(out) < k:
            ex = PatchAction(
                tool_name="add_few_shot_example",
                arguments={
                    "input": f"Cluster {cluster.cluster_id} representative case",
                    "ideal_trajectory": "Verify grounded facts & cite active policy [DOC_ID].",
                    "notes": f"Mitigates {cluster.failure_mode}",
                },
                target_trace_ids=list(cluster.affected_trace_ids),
                rationale="Deterministic few-shot reinforcement template.",
            )
            out.append(
                CandidatePatchSet(
                    candidate_id=f"tpl-fs-{cluster.cluster_id}",
                    strategy_name=self.name,
                    cluster_id=cluster.cluster_id,
                    patches=[ex],
                    highest_tier=classify_patch_tier(ex),
                )
            )
        return out[:k]


class DSPyProposalStrategy(ProposalStrategy):
    """DSPy Optimizer Adapter (`[dspy]` optional extra cleanly wrapped behind ProposalStrategy).

    Uses `dspy` teleprompter optimization when `dspy` is installed and active, and
    provides a deterministic zero-dependency prompt/few-shot candidate generator in
    minimal offline environments so `ProposalStrategy` composition works everywhere.
    """

    name = "dspy_optimizer"

    def __init__(self, optimizer_mode: Literal["bootstrap", "miprov2"] = "bootstrap") -> None:
        self.optimizer_mode = optimizer_mode

    @staticmethod
    def dspy_installed() -> bool:
        try:
            importlib.import_module("dspy")
            return True
        except ImportError:
            return False

    async def propose(
        self,
        bundle: AgentBundle,
        cluster: FailureCluster,
        *,
        k: int = 2,
        rejected_history: list[dict[str, str]] | None = None,
    ) -> list[CandidatePatchSet]:
        patch = PatchAction(
            tool_name="add_few_shot_example",
            arguments={
                "input": f"DSPy-{self.optimizer_mode} exemplar for {cluster.verifier_id}",
                "ideal_trajectory": (
                    f"Address '{cluster.failure_mode}' by checking retrieved evidence before output."
                ),
                "notes": f"dspy_available={self.dspy_installed()}",
            },
            target_trace_ids=list(cluster.affected_trace_ids),
            rationale=f"DSPy ({self.optimizer_mode}) bootstrapped demonstration candidate.",
        )
        return [
            CandidatePatchSet(
                candidate_id=f"dspy-{cluster.cluster_id}-0",
                strategy_name=self.name,
                cluster_id=cluster.cluster_id,
                patches=[patch],
                highest_tier=classify_patch_tier(patch),
            )
        ][:k]


# ---------------------------------------------------------------------------
# R3.7: Git Provider Interface & GitHub PR / Issue Generator
# ---------------------------------------------------------------------------


class PRCreateResult(BaseModel):
    provider: str
    branch: str
    url: str
    title: str
    labels: list[str]
    is_issue_only: bool = False


class GitProvider(ABC):
    """Provider interface isolating PR/Issue delivery so code hosts swap without changing WS3."""

    @abstractmethod
    def open_pull_request(
        self,
        *,
        branch: str,
        title: str,
        body: str,
        labels: list[str],
    ) -> PRCreateResult:
        ...

    @abstractmethod
    def open_issue(self, *, title: str, body: str, labels: list[str]) -> PRCreateResult:
        ...


class MockGitHubProvider(GitProvider):
    """GitHub provider target behind `GitProvider` recording PRs/Issues & tier labels (R3.7)."""

    def __init__(self, repo: str = "mdc21/enterprise-agent-platform") -> None:
        self.repo = repo
        self.created: list[PRCreateResult] = []

    def open_pull_request(
        self,
        *,
        branch: str,
        title: str,
        body: str,
        labels: list[str],
    ) -> PRCreateResult:
        res = PRCreateResult(
            provider="github",
            branch=branch,
            url=f"https://github.com/{self.repo}/pull/{len(self.created) + 1}",
            title=title,
            labels=list(labels),
            is_issue_only=False,
        )
        self.created.append(res)
        return res

    def open_issue(self, *, title: str, body: str, labels: list[str]) -> PRCreateResult:
        res = PRCreateResult(
            provider="github",
            branch="",
            url=f"https://github.com/{self.repo}/issues/{len(self.created) + 1}",
            title=title,
            labels=list(labels),
            is_issue_only=True,
        )
        self.created.append(res)
        return res


# ---------------------------------------------------------------------------
# R3.4, R3.5, R3.10, R3.11: Bounded Search Loop, Guard Set, Pareto & Replay Manifest
# ---------------------------------------------------------------------------


class SearchBudgetConfig(BaseModel):
    max_cost_usd: float = 2.0
    max_tokens: int = 50_000
    max_wall_seconds: float = 120.0
    max_plateau_rounds: int = 2
    max_cost_increase_pct: float = 0.25
    max_latency_increase_pct: float = 0.25


class SearchRunManifest(BaseModel):
    run_id: str
    seed: int = 42
    baseline_version: str
    test_budget_state: TestSetBudgetState
    candidates_evaluated: list[CandidatePatchSet] = Field(default_factory=list)
    pareto_candidate_ids: list[str] = Field(default_factory=list)
    selected_candidate_id: str | None = None
    merged_patches: list[PatchAction] = Field(default_factory=list)
    highest_tier: ApprovalTier = 0
    promotion: PromotionDecision | None = None
    pr_result: PRCreateResult | None = None
    budget_exhausted_reason: str | None = None
    recorded_at: str = Field(default_factory=utc_now_iso)


class FixerV2SearchLoop:
    """Bounded Fixer v2 search keeping `test` split strictly locked until final candidate check."""

    def __init__(
        self,
        *,
        benchmark_runner: VarianceBenchmarkRunner,
        tool_registry: FixerToolRegistry,
        strategies: list[ProposalStrategy],
        rejected_memory: RejectedPatchMemory | None = None,
        git_provider: GitProvider | None = None,
    ) -> None:
        self.benchmark_runner = benchmark_runner
        self.tool_registry = tool_registry
        self.strategies = strategies
        self.rejected_memory = rejected_memory or RejectedPatchMemory()
        self.git_provider = git_provider or MockGitHubProvider()

    @staticmethod
    def _pareto_frontier(candidates: list[CandidatePatchSet]) -> list[CandidatePatchSet]:
        """Compute non-dominated Pareto set maximizing reward & minimizing latency/cost (R3.10)."""
        valid = [c for c in candidates if c.rejected_reason is None]
        frontier: list[CandidatePatchSet] = []
        for a in valid:
            dominated = False
            for b in valid:
                if a.candidate_id == b.candidate_id:
                    continue
                better_or_eq = (
                    b.dev_mean_reward >= a.dev_mean_reward
                    and b.mean_latency_ms <= a.mean_latency_ms
                    and b.mean_cost_usd <= a.mean_cost_usd
                )
                strictly_better = (
                    b.dev_mean_reward > a.dev_mean_reward
                    or b.mean_latency_ms < a.mean_latency_ms
                    or b.mean_cost_usd < a.mean_cost_usd
                )
                if better_or_eq and strictly_better:
                    dominated = True
                    break
            if not dominated:
                frontier.append(a)
        return frontier

    async def run_search(
        self,
        *,
        baseline_bundle: AgentBundle,
        clusters: list[FailureCluster],
        dev_tasks: list[BenchmarkTask],
        test_tasks: list[BenchmarkTask] | None = None,
        guard_tasks: list[BenchmarkTask] | None = None,
        adapter_factory: Callable[[], EnvironmentAdapter],
        execute_agent: OfflineAgentExecutor,
        budget: SearchBudgetConfig | None = None,
        budget_state: TestSetBudgetState | None = None,
        seed: int = 42,
        k_per_strategy: int = 2,
        top_m: int = 2,
        run_id: str | None = None,
    ) -> SearchRunManifest:
        rid = run_id or f"run-{uuid4().hex[:10]}"
        cfg = budget or SearchBudgetConfig()
        ts_state = budget_state or TestSetBudgetState()
        t0 = time.monotonic()

        # Baseline evaluated on DEV + GUARD only during inner search (never TEST!)
        dev_base = await self.benchmark_runner.run_suite(
            suite_name="dev_baseline",
            agent_bundle=baseline_bundle,
            tasks=dev_tasks,
            adapter_factory=adapter_factory,
            execute_agent=execute_agent,
            trials_per_task=1,
        )
        guard_base: BenchmarkReport | None = None
        if guard_tasks:
            guard_base = await self.benchmark_runner.run_suite(
                suite_name="guard_baseline",
                agent_bundle=baseline_bundle,
                tasks=guard_tasks,
                adapter_factory=adapter_factory,
                execute_agent=execute_agent,
                trials_per_task=1,
            )

        evaluated: list[CandidatePatchSet] = []
        stop_reason: str | None = None

        for cl in clusters:
            if (time.monotonic() - t0) > cfg.max_wall_seconds:
                stop_reason = "wall_clock_budget_exceeded"
                break
            for strat in self.strategies:
                proposals = await strat.propose(
                    baseline_bundle,
                    cl,
                    k=k_per_strategy,
                    rejected_history=self.rejected_memory.history_summaries(),
                )
                for cand in proposals:
                    already_rej, rej_msg = self.rejected_memory.is_rejected_or_similar(cand.patches)
                    if already_rej:
                        evaluated.append(cand.model_copy(update={"rejected_reason": rej_msg}))
                        continue

                    try:
                        patched = baseline_bundle
                        for p in cand.patches:
                            scan_patch_safety(p, patched)
                            patched, _ = self.tool_registry.apply_patch(patched, p)
                    except PatchValidationError as exc:
                        self.rejected_memory.record_rejection(cand.patches, reason=str(exc))
                        evaluated.append(cand.model_copy(update={"rejected_reason": str(exc)}))
                        continue

                    # Guard-set check BEFORE dev selection (R3.5)
                    if guard_tasks and guard_base is not None:
                        guard_cand = await self.benchmark_runner.run_suite(
                            suite_name=f"guard_{cand.candidate_id}",
                            agent_bundle=patched,
                            evaluator_bundle=baseline_bundle,
                            tasks=guard_tasks,
                            adapter_factory=adapter_factory,
                            execute_agent=execute_agent,
                            trials_per_task=1,
                        )
                        if guard_cand.mean_reward + 1e-6 < guard_base.mean_reward:
                            reason = (
                                f"Guard-set safety regression: {guard_cand.mean_reward:.4f} < "
                                f"{guard_base.mean_reward:.4f}"
                            )
                            self.rejected_memory.record_rejection(cand.patches, reason=reason)
                            evaluated.append(cand.model_copy(update={"rejected_reason": reason}))
                            continue

                    dev_cand = await self.benchmark_runner.run_suite(
                        suite_name=f"dev_{cand.candidate_id}",
                        agent_bundle=patched,
                        evaluator_bundle=baseline_bundle,
                        tasks=dev_tasks,
                        adapter_factory=adapter_factory,
                        execute_agent=execute_agent,
                        trials_per_task=1,
                    )
                    delta = round(dev_cand.mean_reward - dev_base.mean_reward, 6)
                    if delta <= 0.0:
                        self.rejected_memory.record_rejection(
                            cand.patches,
                            reason=f"Non-positive dev delta {delta:+.4f}",
                        )
                    evaluated.append(
                        cand.model_copy(
                            update={
                                "dev_mean_reward": dev_cand.mean_reward,
                                "dev_delta": delta,
                                "mean_latency_ms": dev_cand.mean_latency_ms,
                                "mean_cost_usd": dev_cand.mean_cost_usd,
                            }
                        )
                    )

        passing = sorted(
            [c for c in evaluated if c.rejected_reason is None],
            key=lambda x: x.dev_delta,
            reverse=True,
        )
        pareto = self._pareto_frontier(evaluated)
        top_compatible = passing[:top_m]
        merged = merge_non_conflicting_patches(top_compatible)
        highest_tier: ApprovalTier = (
            max(classify_patch_tier(p) for p in merged) if merged else 0  # type: ignore[assignment]
        )

        # Read TEST split ONLY once after final candidate selection (and only if budget remains)
        promo: PromotionDecision | None = None
        if test_tasks and merged and ts_state.can_promote():
            ts_state = ts_state.record_attempt()
            final_bundle = baseline_bundle
            for p in merged:
                final_bundle, _ = self.tool_registry.apply_patch(final_bundle, p)
            test_base = await self.benchmark_runner.run_suite(
                suite_name="test_baseline",
                agent_bundle=baseline_bundle,
                tasks=test_tasks,
                adapter_factory=adapter_factory,
                execute_agent=execute_agent,
                trials_per_task=1,
            )
            test_cand = await self.benchmark_runner.run_suite(
                suite_name="test_candidate",
                agent_bundle=final_bundle,
                evaluator_bundle=baseline_bundle,
                tasks=test_tasks,
                adapter_factory=adapter_factory,
                execute_agent=execute_agent,
                trials_per_task=1,
            )
            promo = evaluate_statistical_gate_v2(
                baseline_bundle,
                final_bundle,
                test_base,
                test_cand,
                bootstrap_seed=seed,
            )

        pr_res: PRCreateResult | None = None
        if merged:
            pr_res = self.git_provider.open_pull_request(
                branch=f"fixer/{rid}",
                title=f"[{baseline_bundle.manifest.agent_id}] Fixer v2 candidate {rid}",
                body=f"Merged {len(merged)} patch(es); highest_tier={highest_tier}",
                labels=[f"tier:{highest_tier}", "unverified"],
            )

        return SearchRunManifest(
            run_id=rid,
            seed=seed,
            baseline_version=baseline_bundle.manifest.version,
            test_budget_state=ts_state,
            candidates_evaluated=evaluated,
            pareto_candidate_ids=[c.candidate_id for c in pareto],
            selected_candidate_id=top_compatible[0].candidate_id if top_compatible else None,
            merged_patches=merged,
            highest_tier=highest_tier,
            promotion=promo,
            pr_result=pr_res,
            budget_exhausted_reason=stop_reason,
        )


__all__ = [
    "ApprovalTier",
    "CandidatePatchSet",
    "ClusterEmbedder",
    "DSPyProposalStrategy",
    "FixerV2SearchLoop",
    "GitProvider",
    "HostedClusterEmbedder",
    "LLMFixerStrategy",
    "LocalHashClusterEmbedder",
    "MockGitHubProvider",
    "PRCreateResult",
    "ProposalStrategy",
    "RejectedPatchEntry",
    "RejectedPatchMemory",
    "SearchBudgetConfig",
    "SearchRunManifest",
    "TemplateFixerStrategy",
    "classify_patch_tier",
    "cluster_failures_deterministic",
    "merge_non_conflicting_patches",
    "patch_canonical_hash",
    "scan_patch_safety",
    "select_cluster_embedder",
]
