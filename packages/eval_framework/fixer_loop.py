"""Offline Variance-Aware Benchmark Runner & Six-Step Fixer Optimization Loop.

Implements Functional Spec Section 4.B-C & Tech Spec Section 1.C, 3.D:
1. Initialize baseline AgentBundle (vN)
2. Evaluate vN on Train Suite (N=3 trials per task) via EnvironmentAdapter
3. Aggregate cumulative reward & cluster lowest-scoring trajectories by failure mode
4. Diagnose & Patch using restricted typed Core + Domain Plugin Fixer Tools -> vN+1
5. Validate vN and vN+1 against the strictly hidden Validation Suite (N=3 trials)
6. Promotion Gate: promote vN+1 iff val reward >= +0.03, zero blocking verifier
   regresses below floor, and latency/cost stay within SLA bounds (< 15% increase).
"""

from __future__ import annotations

import json
import logging
import re
import statistics
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from eval_framework.adapters.base import EnvironmentAdapter
from eval_framework.audit import (
    generate_bundle_unified_diff,
    try_create_git_branch,
    write_audit_report,
)
from eval_framework.fixer_tools import FixerToolRegistry, PatchValidationError
from eval_framework.llm_gateway import LLMGateway
from eval_framework.schemas import (
    AgentBundle,
    BenchmarkReport,
    BenchmarkTask,
    ExecutionBundle,
    FailureCluster,
    FixerRunReport,
    PatchAction,
    PromotionDecision,
    TaskVarianceStats,
    TrialResult,
)
from eval_framework.trace_store import TraceStore
from eval_framework.verifier_engine import VerifierEngine

logger = logging.getLogger(__name__)

OfflineAgentExecutor = Callable[
    [AgentBundle, BenchmarkTask, dict[str, Callable[..., Any]]],
    Awaitable[ExecutionBundle],
]


def increment_version_tag(version: str) -> str:
    """Increment 'v1' -> 'v2', 'v12' -> 'v13', etc."""
    match = re.fullmatch(r"v(\d+)", version.strip())
    if match:
        return f"v{int(match.group(1)) + 1}"
    return f"{version}_next"


def load_benchmark_tasks(jsonl_path: Path | str) -> list[BenchmarkTask]:
    """Load BenchmarkTask entries from a train.jsonl or val.jsonl file."""
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Benchmark dataset not found: {path}")

    tasks: list[BenchmarkTask] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        # Support both canonical BenchmarkTask JSON and lightweight RAG dataset rows
        if "user_context" in raw:
            tasks.append(BenchmarkTask.model_validate(raw))
        else:
            access_level = raw.get("access_level", "internal")
            tasks.append(
                BenchmarkTask(
                    id=raw["id"],
                    query=raw["query"],
                    category=raw.get("category", "general"),
                    user_context={"user_id": "offline_eval", "roles": [access_level]},
                    seed_config=raw.get("seed_config", {}),
                    expected={
                        k: v
                        for k, v in raw.items()
                        if k not in {"id", "query", "category", "access_level", "seed_config"}
                    },
                )
            )
    return tasks


class VarianceBenchmarkRunner:
    """Runs N=3 variance-aware trials per task against an isolated EnvironmentAdapter."""

    def __init__(
        self,
        verifier_engine: VerifierEngine,
        trace_store: TraceStore,
    ) -> None:
        self.verifier_engine = verifier_engine
        self.trace_store = trace_store

    async def run_suite(
        self,
        *,
        suite_name: str,
        agent_bundle: AgentBundle,
        tasks: list[BenchmarkTask],
        adapter_factory: Callable[[], EnvironmentAdapter],
        execute_agent: OfflineAgentExecutor,
        trials_per_task: int = 3,
    ) -> BenchmarkReport:
        task_stats_list: list[TaskVarianceStats] = []
        all_verifier_scores: dict[str, list[float]] = {}

        for task in tasks:
            trial_results: list[TrialResult] = []
            for trial_idx in range(trials_per_task):
                adapter = adapter_factory()
                adapter.setup(
                    {
                        "task_id": task.id,
                        "trial_index": trial_idx,
                        **task.seed_config,
                    }
                )
                try:
                    tools = adapter.get_tools()
                    exec_bundle = await execute_agent(agent_bundle, task, tools)
                finally:
                    final_state = adapter.capture_state()

                exec_bundle.environment = "offline_eval"
                exec_bundle.task_id = task.id
                exec_bundle.final_env_state = final_state
                exec_bundle.metadata = {
                    **exec_bundle.metadata,
                    "suite_name": suite_name,
                    "trial_index": trial_idx,
                    "expected": task.expected,
                }

                eval_rec = await self.verifier_engine.evaluate_stage(
                    exec_bundle,
                    agent_bundle,
                    modes=("pre_delivery", "async_post"),
                    stage="offline_full",
                    enforce_blocking_timeout=False,
                )

                self.trace_store.save_trace(exec_bundle, redact_pii=False)
                self.trace_store.save_evaluation(eval_rec)

                v_scores: dict[str, float] = {}
                explanations: dict[str, str] = {}
                failed_vids: list[str] = []
                errored_vids: list[str] = []
                for res in eval_rec.results:
                    if res.errored:
                        errored_vids.append(f"{res.verifier_id}({res.reason_code})")
                    if res.skipped:
                        continue
                    v_scores[res.verifier_id] = res.score
                    explanations[res.verifier_id] = res.explanation
                    if not eval_rec.has_verifier_errors:
                        all_verifier_scores.setdefault(res.verifier_id, []).append(res.score)
                    if not res.passed:
                        failed_vids.append(res.verifier_id)

                # Offline: an errored verifier invalidates the trial instead of shrinking denominator
                trial_invalidated = bool(errored_vids)
                invalidation_reason = (
                    f"Verifier error(s): {', '.join(errored_vids)}" if trial_invalidated else None
                )

                total_tokens = int(
                    exec_bundle.token_usage.get("total_tokens")
                    or (
                        exec_bundle.token_usage.get("prompt_tokens", 0)
                        + exec_bundle.token_usage.get("candidates_tokens", 0)
                        + exec_bundle.token_usage.get("completion_tokens", 0)
                    )
                )
                trial_results.append(
                    TrialResult(
                        task_id=task.id,
                        trial_index=trial_idx,
                        trace_id=exec_bundle.trace_id,
                        cumulative_reward=0.0 if trial_invalidated else eval_rec.cumulative_reward,
                        latency_ms=exec_bundle.latency_ms,
                        cost_usd=exec_bundle.cost_usd,
                        token_count=total_tokens,
                        verifier_scores=v_scores,
                        blocking_passed=False if trial_invalidated else eval_rec.passed_all_blocking,
                        failed_verifiers=failed_vids,
                        explanations=explanations,
                        invalidated=trial_invalidated,
                        invalidation_reason=invalidation_reason,
                    )
                )

            rewards = [t.cumulative_reward for t in trial_results]
            variance = statistics.pvariance(rewards) if len(rewards) > 1 else 0.0
            task_stats_list.append(
                TaskVarianceStats(
                    task_id=task.id,
                    category=task.category,
                    trials=trial_results,
                    mean_reward=round(statistics.mean(rewards), 6),
                    min_reward=round(min(rewards), 6),
                    variance_reward=round(variance, 6),
                    mean_latency_ms=round(statistics.mean(t.latency_ms for t in trial_results), 2),
                    mean_cost_usd=round(statistics.mean(t.cost_usd for t in trial_results), 8),
                    mean_tokens=round(statistics.mean(t.token_count for t in trial_results), 2),
                )
            )

        if not task_stats_list:
            return BenchmarkReport(
                suite_name=suite_name,
                agent_id=agent_bundle.manifest.agent_id,
                agent_version=agent_bundle.manifest.version,
                trials_per_task=trials_per_task,
            )

        per_verifier_mean = {
            vid: round(statistics.mean(scores), 4)
            for vid, scores in all_verifier_scores.items()
            if scores
        }
        per_verifier_min = {
            vid: round(min(scores), 4)
            for vid, scores in all_verifier_scores.items()
            if scores
        }

        invalidated_count = sum(
            1 for ts in task_stats_list for t in ts.trials if t.invalidated
        )
        return BenchmarkReport(
            suite_name=suite_name,
            agent_id=agent_bundle.manifest.agent_id,
            agent_version=agent_bundle.manifest.version,
            trials_per_task=trials_per_task,
            task_stats=task_stats_list,
            mean_reward=round(statistics.mean(ts.mean_reward for ts in task_stats_list), 6),
            min_reward=round(min(ts.min_reward for ts in task_stats_list), 6),
            mean_variance=round(statistics.mean(ts.variance_reward for ts in task_stats_list), 6),
            mean_latency_ms=round(
                statistics.mean(ts.mean_latency_ms for ts in task_stats_list), 2
            ),
            mean_cost_usd=round(statistics.mean(ts.mean_cost_usd for ts in task_stats_list), 8),
            mean_tokens=round(statistics.mean(ts.mean_tokens for ts in task_stats_list), 2),
            invalidated_trials=invalidated_count,
            per_verifier_mean=per_verifier_mean,
            per_verifier_min=per_verifier_min,
        )


def cluster_failures(
    report: BenchmarkReport,
    *,
    score_cutoff: float = 0.85,
) -> list[FailureCluster]:
    """Step 3: Cluster lowest-scoring trajectories by dominant failing verifier."""
    buckets: dict[str, dict[str, Any]] = {}

    for ts in report.task_stats:
        for trial in ts.trials:
            for vid, score in trial.verifier_scores.items():
                if score >= score_cutoff and vid not in trial.failed_verifiers:
                    continue
                entry = buckets.setdefault(
                    vid,
                    {
                        "trace_ids": [],
                        "task_ids": set(),
                        "scores": [],
                        "explanations": [],
                    },
                )
                entry["trace_ids"].append(trial.trace_id)
                entry["task_ids"].add(trial.task_id)
                entry["scores"].append(score)
                exp = trial.explanations.get(vid)
                if exp and exp not in entry["explanations"]:
                    entry["explanations"].append(exp)

    clusters: list[FailureCluster] = []
    for vid, data in buckets.items():
        clusters.append(
            FailureCluster(
                failure_mode=f"low_{vid}",
                verifier_id=vid,
                affected_trace_ids=data["trace_ids"],
                affected_task_ids=sorted(data["task_ids"]),
                mean_score=round(statistics.mean(data["scores"]), 4),
                sample_explanations=data["explanations"][:5],
            )
        )
    # Worst failure clusters first
    clusters.sort(key=lambda c: (c.mean_score, -len(c.affected_trace_ids)))
    return clusters


def evaluate_promotion_gate(
    baseline_bundle: AgentBundle,
    candidate_bundle: AgentBundle,
    val_baseline: BenchmarkReport,
    val_candidate: BenchmarkReport,
) -> PromotionDecision:
    """Step 6: Enforce all three Promotion Gate conditions on the hidden Validation Suite."""
    min_gain = baseline_bundle.manifest.promotion_min_reward_gain
    profile = baseline_bundle.manifest.execution_profile

    reward_delta = round(val_candidate.mean_reward - val_baseline.mean_reward, 6)
    reasons: list[str] = []

    # Condition 1: Validation cumulative reward improves by at least +0.03
    gain_ok = reward_delta >= min_gain
    reasons.append(
        f"Validation reward delta {reward_delta:+.4f} "
        f"({'PASS' if gain_ok else 'FAIL'}: requires >= +{min_gain:.2f})."
    )

    # Condition 2: No blocking verifier regresses below its floor threshold
    blocking_regressions: list[str] = []
    for spec in candidate_bundle.verifiers:
        if not spec.enabled or spec.mode not in ("pre_action", "pre_delivery"):
            continue
        cand_score = val_candidate.per_verifier_mean.get(spec.verifier_id)
        if cand_score is not None and cand_score < spec.threshold:
            blocking_regressions.append(
                f"{spec.verifier_id} ({cand_score:.4f} < floor {spec.threshold:.2f})"
            )
    blocking_ok = not blocking_regressions
    reasons.append(
        "All blocking verifiers above floor threshold (PASS)."
        if blocking_ok
        else f"Blocking verifier floor regressions (FAIL): {', '.join(blocking_regressions)}."
    )

    # Condition 3: Latency and token cost remain within Execution Profile SLA bounds (< 15% increase)
    latency_change_pct = (
        (val_candidate.mean_latency_ms - val_baseline.mean_latency_ms) / val_baseline.mean_latency_ms
        if val_baseline.mean_latency_ms > 0
        else 0.0
    )
    if val_baseline.mean_cost_usd > 0:
        cost_change_pct = (
            val_candidate.mean_cost_usd - val_baseline.mean_cost_usd
        ) / val_baseline.mean_cost_usd
    elif val_baseline.mean_tokens > 0:
        cost_change_pct = (
            val_candidate.mean_tokens - val_baseline.mean_tokens
        ) / val_baseline.mean_tokens
    else:
        cost_change_pct = 0.0

    latency_ok = latency_change_pct <= profile.max_latency_increase_pct
    cost_ok = cost_change_pct <= profile.max_cost_increase_pct
    reasons.append(
        f"Latency change {latency_change_pct:+.1%} "
        f"({'PASS' if latency_ok else 'FAIL'}: limit <= +{profile.max_latency_increase_pct:.0%})."
    )
    reasons.append(
        f"Cost/token change {cost_change_pct:+.1%} "
        f"({'PASS' if cost_ok else 'FAIL'}: limit <= +{profile.max_cost_increase_pct:.0%})."
    )

    promoted = gain_ok and blocking_ok and latency_ok and cost_ok
    return PromotionDecision(
        promoted=promoted,
        baseline_version=baseline_bundle.manifest.version,
        candidate_version=candidate_bundle.manifest.version,
        baseline_val_reward=val_baseline.mean_reward,
        candidate_val_reward=val_candidate.mean_reward,
        reward_delta=reward_delta,
        min_required_gain=min_gain,
        blocking_regressions=blocking_regressions,
        latency_change_pct=round(latency_change_pct, 4),
        cost_change_pct=round(cost_change_pct, 4),
        reasons=reasons,
    )


class FixerOptimizationLoop:
    """Six-Step Automated Diagnostic & Patching Harness (Functional Spec Sec 4.C)."""

    def __init__(
        self,
        *,
        benchmark_runner: VarianceBenchmarkRunner,
        tool_registry: FixerToolRegistry,
        llm_gateway: LLMGateway,
        trace_store: TraceStore,
    ) -> None:
        self.benchmark_runner = benchmark_runner
        self.tool_registry = tool_registry
        self.llm_gateway = llm_gateway
        self.trace_store = trace_store

    async def propose_patches(
        self,
        baseline_bundle: AgentBundle,
        failure_clusters: list[FailureCluster],
    ) -> list[PatchAction]:
        """Ask the Fixer Agent to propose strictly schema-validated patches from Train failures."""
        if not failure_clusters:
            return []

        system_prompt = (
            "You are an Enterprise Agent Fixer Architect. Diagnose the root causes of the "
            "provided Train Suite failure clusters and propose minimal, high-impact patches "
            "using ONLY the declared schema-validated patch tools.\n"
            "Rules:\n"
            "1. Inspect `current_domain_config` and `prompt_files` carefully before proposing edits.\n"
            "2. Directly address the root cause cited in `sample_explanations` (e.g., incorrect "
            "boolean flags, thresholds, retry limits, or missing prompt instructions).\n"
            "3. NEVER emit no-op patches that set a parameter to its already-current value.\n"
            "4. In `arguments`, include ONLY the specific fields you are changing (omit unchanged "
            "fields rather than passing null).\n"
            "5. Populate `target_trace_ids` with the exact failing trace IDs from the cluster.\n"
            "6. Never invent unregistered tools.\n"
            "Output strictly JSON of the form:\n"
            '{"patches": [{"tool_name": "...", "arguments": {...}, '
            '"target_trace_ids": ["..."], "rationale": "..."}]}'
        )
        user_payload = {
            "agent_id": baseline_bundle.manifest.agent_id,
            "baseline_version": baseline_bundle.manifest.version,
            "current_domain_config": baseline_bundle.domain_config,
            "prompt_files": {
                name: text[:1500] for name, text in baseline_bundle.prompts.items()
            },
            "available_tools": self.tool_registry.list_schemas(),
            "failure_clusters": [c.model_dump(mode="json") for c in failure_clusters],
        }
        resp = await self.llm_gateway.acomplete(
            model_spec=baseline_bundle.manifest.model_routing.fixer_model,
            system_prompt=system_prompt,
            user_prompt=json.dumps(user_payload, indent=2),
            temperature=0.1,
            max_output_tokens=1500,
            json_mode=True,
        )

        parsed = json.loads(resp.text)
        raw_patches = parsed.get("patches", [])
        return [PatchAction.model_validate(item) for item in raw_patches]

    async def run(
        self,
        *,
        baseline_bundle: AgentBundle,
        versions_dir: Path,
        train_tasks: list[BenchmarkTask],
        val_tasks: list[BenchmarkTask],
        adapter_factory: Callable[[], EnvironmentAdapter],
        execute_agent: OfflineAgentExecutor,
        trials_per_task: int = 3,
        create_git_branch: bool = False,
        repo_root: Path | None = None,
        override_patches: list[PatchAction] | None = None,
    ) -> FixerRunReport:
        """Execute all six steps of the Fixer Optimization Loop with full auditability."""
        # Step 1: Initialize
        baseline_version = baseline_bundle.manifest.version
        candidate_version = increment_version_tag(baseline_version)

        # Step 2: Evaluate vN on Train Suite (N=3 trials)
        train_baseline = await self.benchmark_runner.run_suite(
            suite_name="train",
            agent_bundle=baseline_bundle,
            tasks=train_tasks,
            adapter_factory=adapter_factory,
            execute_agent=execute_agent,
            trials_per_task=trials_per_task,
        )

        # Step 3: Aggregate & cluster lowest-scoring trajectories by failure mode
        clusters = cluster_failures(train_baseline)

        # Step 4: Diagnose & Patch vN -> vN+1 using restricted Core + Domain Plugin tools
        proposed = (
            override_patches
            if override_patches is not None
            else await self.propose_patches(baseline_bundle, clusters)
        )

        candidate_bundle = baseline_bundle.model_copy(deep=True)
        candidate_bundle = candidate_bundle.model_copy(
            update={
                "manifest": candidate_bundle.manifest.model_copy(
                    update={"version": candidate_version}
                )
            }
        )

        applied_patches: list[PatchAction] = []
        for patch in proposed:
            try:
                candidate_bundle, applied = self.tool_registry.apply_patch(
                    candidate_bundle, patch
                )
                applied_patches.append(applied)
            except PatchValidationError as exc:
                logger.warning("Rejected invalid Fixer patch %s: %s", patch.tool_name, exc)
                self.trace_store.log_audit_event(
                    "fixer_patch_rejected",
                    {"tool_name": patch.tool_name, "error": str(exc)},
                )

        git_branch: str | None = None
        if create_git_branch and repo_root is not None:
            branch = f"fixer/{baseline_bundle.manifest.agent_id}-{candidate_version}"
            git_branch = try_create_git_branch(repo_root, branch)

        baseline_dir = baseline_bundle.bundle_dir or (versions_dir / baseline_version)
        candidate_dir = versions_dir / candidate_version
        candidate_bundle.save_to_dir(candidate_dir)
        candidate_bundle.bundle_dir = candidate_dir

        # Step 5: Validate vN and vN+1 against the strictly hidden Validation Suite (N=3 trials)
        val_baseline = await self.benchmark_runner.run_suite(
            suite_name="validation",
            agent_bundle=baseline_bundle,
            tasks=val_tasks,
            adapter_factory=adapter_factory,
            execute_agent=execute_agent,
            trials_per_task=trials_per_task,
        )
        val_candidate = await self.benchmark_runner.run_suite(
            suite_name="validation",
            agent_bundle=candidate_bundle,
            tasks=val_tasks,
            adapter_factory=adapter_factory,
            execute_agent=execute_agent,
            trials_per_task=trials_per_task,
        )

        # Step 6: Promotion Gate & Auditable Report
        promotion = evaluate_promotion_gate(
            baseline_bundle,
            candidate_bundle,
            val_baseline,
            val_candidate,
        )
        diff_text = generate_bundle_unified_diff(
            baseline_dir,
            candidate_dir,
            baseline_label=baseline_version,
            candidate_label=candidate_version,
        )

        audit_path = candidate_dir / "audit_report.md"
        report = FixerRunReport(
            baseline_version=baseline_version,
            candidate_version=candidate_version,
            train_baseline=train_baseline,
            failure_clusters=clusters,
            patches_applied=applied_patches,
            val_baseline=val_baseline,
            val_candidate=val_candidate,
            promotion=promotion,
            git_branch=git_branch,
            git_diff=diff_text,
            audit_report_path=str(audit_path),
        )
        write_audit_report(report, audit_path)

        self.trace_store.log_audit_event(
            "fixer_run_completed",
            {
                "run_id": report.run_id,
                "baseline_version": baseline_version,
                "candidate_version": candidate_version,
                "promoted": promotion.promoted,
                "reward_delta": promotion.reward_delta,
                "patches_applied": len(applied_patches),
                "audit_report_path": str(audit_path),
            },
        )
        return report
