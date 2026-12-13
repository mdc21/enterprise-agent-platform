"""End-to-end tests for Fixer Tools, RAGSnapshotAdapter, N=3 Benchmarks, and Six-Step Fixer Loop."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.rag_km_agent.config import (
    DEFAULT_CORPUS_DIR,
    load_agent_bundle,
    parse_rag_domain_config,
)
from agents.rag_km_agent.embeddings import LocalHashEmbeddingProvider
from agents.rag_km_agent.fixer_plugins import build_rag_fixer_registry
from agents.rag_km_agent.generator import RAGGeneratorAgent
from agents.rag_km_agent.local_rag import RAGSnapshotAdapter
from agents.rag_km_agent.verifiers import build_rag_verifier_registry
from eval_framework.fixer_loop import (
    FixerOptimizationLoop,
    VarianceBenchmarkRunner,
    evaluate_promotion_gate,
)
from eval_framework.fixer_tools import PatchValidationError
from eval_framework.llm_gateway import LLMGateway
from eval_framework.schemas import (
    AgentBundle,
    BenchmarkReport,
    BenchmarkTask,
    PatchAction,
    UserContext,
)
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import VerifierEngine


def test_fixer_tools_enforce_schema_token_cap_and_reject_unknown_tools():
    bundle = load_agent_bundle("v1")
    registry = build_rag_fixer_registry()

    # 1. Valid domain plugin patch (update_retrieval_config)
    updated, applied = registry.apply_patch(
        bundle,
        PatchAction(
            tool_name="update_retrieval_config",
            arguments={"top_k": 4, "recency_boost_weight": 0.30, "include_deprecated": False},
            rationale="Reduce noise and strengthen recency boost.",
        ),
    )
    assert applied.applied is True
    assert updated.domain_config["retrieval"]["top_k"] == 4
    assert updated.domain_config["retrieval"]["recency_boost_weight"] == 0.30

    # 2. Valid Core Platform Tool: edit_prompt_section
    updated2, _ = registry.apply_patch(
        updated,
        PatchAction(
            tool_name="edit_prompt_section",
            arguments={
                "prompt_file": "system.md",
                "section": "Recency and Policy Conflicts",
                "content": "Strictly quote active 2026 policies and ignore deprecated 2024/2025 limits.",
            },
        ),
    )
    assert "Strictly quote active 2026 policies" in updated2.prompts["system.md"]

    # 3. Token cap violation rejected
    with pytest.raises(PatchValidationError, match="token cap"):
        registry.apply_patch(
            updated2,
            PatchAction(
                tool_name="edit_prompt_section",
                arguments={
                    "prompt_file": "system.md",
                    "section": "Formatting",
                    "content": "word " * 5000,
                },
            ),
        )

    # 4. Arbitrary / unregistered tool rejected (Fixer cannot write arbitrary code)
    with pytest.raises(PatchValidationError, match="disallowed or unregistered"):
        registry.apply_patch(
            bundle,
            PatchAction(tool_name="exec_python_code", arguments={"code": "print('hack')"}),
        )

    # 5. Out-of-bounds domain config rejected
    with pytest.raises(PatchValidationError, match="Schema validation failed"):
        registry.apply_patch(
            bundle,
            PatchAction(tool_name="update_retrieval_config", arguments={"top_k": 999}),
        )

    # 6. No-op patch (all parameters already equal current values) rejected
    with pytest.raises(PatchValidationError, match="No-op patch rejected"):
        registry.apply_patch(
            bundle,
            PatchAction(tool_name="update_retrieval_config", arguments={"recency_half_life_days": 365}),
        )


def test_promotion_gate_enforces_all_three_conditions():
    baseline = load_agent_bundle("v1")
    candidate = baseline.model_copy(
        update={"manifest": baseline.manifest.model_copy(update={"version": "v2"})}
    )

    val_base = BenchmarkReport(
        suite_name="validation",
        agent_id="rag_km_agent",
        agent_version="v1",
        trials_per_task=3,
        mean_reward=0.75,
        mean_latency_ms=100.0,
        mean_cost_usd=0.001,
        per_verifier_mean={"citation_validity": 0.90, "source_grounding": 0.80},
    )

    # Case A: Passes all 3 checks (+0.08 gain, blocking >= floor, +5% latency/cost)
    val_good = val_base.model_copy(
        update={
            "agent_version": "v2",
            "mean_reward": 0.83,
            "mean_latency_ms": 105.0,
            "mean_cost_usd": 0.00105,
            "per_verifier_mean": {"citation_validity": 0.95, "source_grounding": 0.85},
        }
    )
    decision_ok = evaluate_promotion_gate(baseline, candidate, val_base, val_good)
    assert decision_ok.promoted is True

    # Case B: Fails blocking floor regression (source_grounding < 0.75) despite high mean
    val_block_reg = val_good.model_copy(
        update={"per_verifier_mean": {"citation_validity": 0.98, "source_grounding": 0.70}}
    )
    decision_block = evaluate_promotion_gate(baseline, candidate, val_base, val_block_reg)
    assert decision_block.promoted is False
    assert any("source_grounding" in r for r in decision_block.blocking_regressions)

    # Case C: Fails latency SLA (> +15% increase)
    val_slow = val_good.model_copy(update={"mean_latency_ms": 130.0})
    decision_slow = evaluate_promotion_gate(baseline, candidate, val_base, val_slow)
    assert decision_slow.promoted is False


@pytest.mark.asyncio
async def test_full_six_step_fixer_loop_promotes_v2_with_audit_diff(tmp_path: Path):
    """End-to-end offline Fixer loop: v1 has include_deprecated=True causing recency failures;
    Fixer calls update_retrieval_config(include_deprecated=False) + edit_prompt_section -> v2
    is validated with N=3 trials on hidden val suite, promoted, and writes git diff + audit_report.md.
    """
    versions_dir = tmp_path / "versions"
    v1_orig = load_agent_bundle("v1")

    # Configure degraded v1 (includes deprecated docs, mock cross-model routing)
    v1_domain = dict(v1_orig.domain_config)
    v1_domain["retrieval"] = {
        **v1_domain["retrieval"],
        "include_deprecated": True,
        "recency_boost_weight": 0.0,
    }
    v1_bundle = v1_orig.model_copy(
        update={
            "manifest": v1_orig.manifest.model_copy(
                update={
                    "model_routing": v1_orig.manifest.model_routing.model_copy(
                        update={
                            "generator_model": "mock/gen_alpha",
                            "fast_judge_model": "mock/judge_beta",
                            "cross_model_judge_model": "mock/judge_beta",
                            "fixer_model": "mock/judge_beta",
                        }
                    )
                }
            ),
            "domain_config": v1_domain,
            "protected_policy": v1_orig.protected_policy.model_copy(
                update={
                    "gate_policy": v1_orig.protected_policy.gate_policy.model_copy(
                        update={"min_tasks": 2}
                    )
                }
            ),
        }
    )
    v1_dir = v1_bundle.save_to_dir(versions_dir / "v1")
    v1_bundle = AgentBundle.from_dir(v1_dir)

    def _mock_llm(model_spec: str, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        # 1. Fixer Agent call
        if "fixer architect" in system_prompt.lower():
            payload = json.loads(user_prompt)
            trace_ids = [
                tid
                for cluster in payload.get("failure_clusters", [])
                for tid in cluster.get("affected_trace_ids", [])[:2]
            ]
            return json.dumps(
                {
                    "patches": [
                        {
                            "tool_name": "update_retrieval_config",
                            "arguments": {
                                "include_deprecated": False,
                                "recency_boost_weight": 0.25,
                            },
                            "target_trace_ids": trace_ids,
                            "rationale": "Filter deprecated 2024 policies to eliminate stale citations.",
                        },
                        {
                            "tool_name": "edit_prompt_section",
                            "arguments": {
                                "prompt_file": "system.md",
                                "section": "Recency and Policy Conflicts",
                                "content": (
                                    "Always prioritize active 2026 policies and ignore superseded "
                                    "2024/2025 documents."
                                ),
                            },
                            "target_trace_ids": trace_ids,
                            "rationale": "Reinforce active-policy preference in system prompt.",
                        },
                    ]
                }
            )

        # 2. Judge Verifier calls
        if json_mode:
            if "recency" in system_prompt.lower():
                has_stale = "HR-REMOTE-2024-v1" in user_prompt or "FIN-TRAVEL-2024-v2" in user_prompt
                return json.dumps(
                    {
                        "score": 0.2 if has_stale else 1.0,
                        "explanation": (
                            "Cited deprecated 2024 policy."
                            if has_stale
                            else "Uses active 2026 policy."
                        ),
                    }
                )
            if "grounding" in system_prompt.lower():
                has_stale = "HR-REMOTE-2024-v1" in user_prompt or "FIN-TRAVEL-2024-v2" in user_prompt
                return json.dumps(
                    {
                        "score": 0.78 if has_stale else 0.96,
                        "explanation": "Grounded in retrieved excerpts.",
                    }
                )
            return json.dumps({"score": 0.95, "explanation": "Complete answer."})

        # 3. Generator Agent call: if deprecated doc is present in prompt context, simulate stale slip
        if "HR-REMOTE-2024-v1" in user_prompt:
            return "New hires receive a $1,000 one-time home office stipend [HR-REMOTE-2024-v1]."
        if "FIN-TRAVEL-2024-v2" in user_prompt:
            return "Daily meals are capped at $75/day [FIN-TRAVEL-2024-v2]."
        if "HR-REMOTE-2026-v3" in user_prompt:
            return "Employees receive a $750 annual ergonomic refresh stipend [HR-REMOTE-2026-v3]."
        return "Daily meals in Tier-1 cities are capped at $125/day [FIN-TRAVEL-2026-v3]."

    gateway = LLMGateway(mock_handler=_mock_llm)
    store = SQLiteTraceStore(tmp_path / "eval_store")
    registry = build_rag_verifier_registry(gateway, v1_bundle)
    engine = VerifierEngine(registry, trace_store=store)
    runner = VarianceBenchmarkRunner(engine, store)
    fixer_loop = FixerOptimizationLoop(
        benchmark_runner=runner,
        tool_registry=build_rag_fixer_registry(),
        llm_gateway=gateway,
        trace_store=store,
    )

    train_tasks = [
        BenchmarkTask(
            id="t1",
            query="What is the current home office ergonomic stipend?",
            category="recency_conflict",
            user_context=UserContext(user_id="eval", roles=["internal"]),
        )
    ]
    val_tasks = [
        BenchmarkTask(
            id="v1",
            query="What is the daily meal allowance and hotel cap for business travel?",
            category="recency_conflict",
            user_context=UserContext(user_id="eval", roles=["internal"]),
        ),
        BenchmarkTask(
            id="v2",
            query="What is the current home office ergonomic stipend?",
            category="recency_conflict",
            user_context=UserContext(user_id="eval", roles=["internal"]),
        ),
    ]

    embedder = LocalHashEmbeddingProvider(dimension=128)

    async def _execute_agent(agent_bundle: AgentBundle, task: BenchmarkTask, tools):
        agent = RAGGeneratorAgent(bundle=agent_bundle, llm_gateway=gateway)
        exec_bundle = await agent.execute_bundle(
            task.query,
            user_context=task.user_context,
            environment="offline_eval",
            search_tool=tools["search_knowledge_base"],
        )
        # Stabilize sub-millisecond mock wall-clock jitter in CI
        exec_bundle.latency_ms = 120.0
        return exec_bundle

    report = await fixer_loop.run(
        baseline_bundle=v1_bundle,
        versions_dir=versions_dir,
        train_tasks=train_tasks,
        val_tasks=val_tasks,
        adapter_factory=lambda: RAGSnapshotAdapter(
            corpus_dir=DEFAULT_CORPUS_DIR,
            embedding_provider=embedder,
            retrieval_config=parse_rag_domain_config(v1_bundle).retrieval,
        ),
        execute_agent=_execute_agent,
        trials_per_task=3,
        create_git_branch=False,
        auto_promote=True,
        prompt_patch_approved_by="qa_reviewer",
    )

    assert report.baseline_version == "v1"
    assert report.candidate_version.startswith("cand_")
    assert report.promoted_version == "v2"
    assert "candidates" in report.candidate_dir
    assert report.train_baseline.trials_per_task == 3
    assert report.val_candidate.trials_per_task == 3
    assert len(report.patches_applied) == 2
    assert report.promotion.verdict == "promote"
    assert report.promotion.promoted is True
    assert report.promotion.ci_lower_90 > 0.0
    assert report.promotion.reward_delta >= 0.03
    assert "include_deprecated: false" in report.git_diff
    assert report.audit_report_path is not None

    audit_md = Path(report.audit_report_path).read_text(encoding="utf-8")
    assert "PROMOTE" in audit_md
    assert "Evaluator Digest" in audit_md
    assert "Linked Failing Trace IDs" in audit_md
    assert "update_retrieval_config" in audit_md
    assert "```diff" in audit_md


def test_rag_km_fix_cli_parser():
    from agents.rag_km_agent.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(
        ["--version", "v1", "fix", "--trials", "3", "--train-limit", "5", "--git-branch"]
    )
    assert args.command == "fix"
    assert args.trials == 3
    assert args.train_limit == 5
    assert args.git_branch is True
