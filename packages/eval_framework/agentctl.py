"""Unified Registry-Driven Platform CLI (`agentctl`) — Phase 4 Wave A (Items A1 & A3).

Discovers every registered agent dynamically via `AgentRegistry` (`eval_framework.agents`
entry-point group). Zero hardcoded agent names, zero domain/UI imports.

Commands:
- `agentctl list-agents`
- `agentctl run <agent_id> "<query>"`
- `agentctl benchmark <agent_id>`
- `agentctl fix <agent_id>`
- `agentctl ci-gate <agent_id> --tier t1|t2`
- `agentctl aa-check <agent_id>`
- `agentctl drift-check <agent_id>`
- `agentctl rollback <agent_id> <target_version> --reason "..."`
- `agentctl verify-audit-chain`
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from eval_framework.calibration import (
    compute_calibration_analytics,
    serialize_for_blind_review,
)
from eval_framework.cassettes import CassetteStore
from eval_framework.evidence_pack import verify_evidence_pack
from eval_framework.fixer_loop import (
    FixerOptimizationLoop,
    VarianceBenchmarkRunner,
    load_benchmark_tasks,
)
from eval_framework.ingest import TraceIngestor, assess_agent_capability
from eval_framework.llm_gateway import LLMGateway
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.registry import AgentPlugin, AgentRegistry
from eval_framework.schemas import AgentBundle, FixerRunReport, UserContext
from eval_framework.statistical_gate import (
    EXIT_CODE_BY_VERDICT,
    evaluate_statistical_gate_v2,
)
from eval_framework.store_cli import build_trace_store_from_env
from eval_framework.trace_store import TraceStore
from eval_framework.verifier_engine import VerifierEngine
from eval_framework.version_registry import VersionRegistry

AGENT_SHORT_ALIASES: dict[str, str] = {
    "rag-km": "rag_km_agent",
    "it-crm": "it_crm_agent",
}

AGENT_FIRST_COMMANDS: frozenset[str] = frozenset(
    {
        "ingest",
        "query",
        "run",
        "benchmark",
        "fix",
        "regressions",
        "calibrate",
        "promote",
        "rollback",
        "verify-audit",
        "verify-audit-chain",
        "ci-gate",
        "aa-check",
        "drift-check",
        "capability",
    }
)


def _make_offline_mock_gateway() -> LLMGateway:
    """Deterministic zero-cost mock gateway for CI T1 offline smoke runs when no cassette exists."""

    def _handler(model_spec: str, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        if json_mode:
            if "actions" in system_prompt.lower() or "ticket" in system_prompt.lower():
                return json.dumps(
                    {
                        "actions": [{"tool_name": "lookup_ticket", "arguments": {"ticket_id": "TKT-1001"}}],
                        "summary": "Offline T1 smoke verification action.",
                    }
                )
            return json.dumps({"score": 0.90, "explanation": "Offline T1 deterministic judge pass."})
        return "I cannot answer this based on the available enterprise knowledge base documents."

    return LLMGateway(mock_handler=_handler)


def _with_mock_routing(bundle: AgentBundle) -> AgentBundle:
    return bundle.model_copy(
        update={
            "manifest": bundle.manifest.model_copy(
                update={
                    "model_routing": bundle.manifest.model_routing.model_copy(
                        update={
                            "generator_model": "mock/t1_gen",
                            "fast_judge_model": "mock/t1_judge",
                            "cross_model_judge_model": "mock/t1_judge",
                            "fixer_model": "mock/t1_fixer",
                        }
                    )
                }
            )
        }
    )


def _build_gateway(args: argparse.Namespace, *, force_mock: bool = False) -> LLMGateway:
    cassette_dir = getattr(args, "cassette_dir", None)
    cassette_mode = getattr(args, "cassette_mode", "replay")
    cost_cap = getattr(args, "cost_cap_usd", None)
    cassette = CassetteStore(cassette_dir, mode=cassette_mode) if cassette_dir else None
    if force_mock and cassette is None:
        return _make_offline_mock_gateway()
    return LLMGateway(cassette_store=cassette, cost_cap_usd=cost_cap)


def _get_store(args: argparse.Namespace) -> TraceStore:
    store_dir = getattr(args, "store_dir", None)
    return build_trace_store_from_env(store_dir)


def _get_api_bearer_token() -> str:
    """Resolve API bearer token from env or exit 1 with a clear error (T4-D6-5)."""
    token = (os.getenv("EVAL_API_TOKEN") or os.getenv("AGENTCTL_API_TOKEN") or "").strip()
    if not token:
        raise PermissionError(
            "Missing bearer token: set EVAL_API_TOKEN or AGENTCTL_API_TOKEN before calling API-backed commands."
        )
    return token


def _resolve_plugin(registry: AgentRegistry, agent_id: str) -> AgentPlugin:
    canonical = AGENT_SHORT_ALIASES.get(agent_id, agent_id)
    return registry.get(canonical)


def cmd_list_agents(args: argparse.Namespace, registry: AgentRegistry) -> int:
    rows: list[dict[str, Any]] = []
    for plugin in registry.list_plugins():
        try:
            active_ver = VersionRegistry(plugin.agent_dir).resolve_active_version()
        except FileNotFoundError:
            active_ver = "unknown"
        rows.append(
            {
                "agent_id": plugin.agent_id,
                "active_version": active_ver,
                "agent_dir": str(plugin.agent_dir),
                "datasets_dir": str(plugin.datasets_dir),
                "description": plugin.description,
            }
        )
    print(json.dumps({"agents": rows}, indent=2))
    return 0


def cmd_run(args: argparse.Namespace, registry: AgentRegistry) -> int:
    plugin = _resolve_plugin(registry, args.agent_id)
    bundle = plugin.load_bundle(args.version, None)
    store = _get_store(args)
    gateway = _build_gateway(args, force_mock=args.mock)
    if args.mock:
        bundle = _with_mock_routing(bundle)
    v_reg = plugin.build_verifier_registry(gateway, bundle)
    engine = VerifierEngine(v_reg, trace_store=store)
    gate = OnlineGateMiddleware(engine, store)
    u_ctx = UserContext(user_id=args.user_id, roles=[r.strip() for r in args.roles.split(",") if r.strip()])
    runner_cb = plugin.create_online_runner(
        bundle,
        gateway,
        gate,
        u_ctx,
        {"backend": args.backend} if args.backend else {},
    )

    async def _go():
        outcome = await gate.execute_with_gates(
            task_input=args.query,
            agent_bundle=bundle,
            run_agent=runner_cb,
            schedule_async_grading=True,
        )
        await gate.drain_background_tasks()
        return outcome

    outcome = asyncio.run(_go())
    print(
        json.dumps(
            {
                "agent_id": plugin.agent_id,
                "agent_version": outcome.bundle.agent_version,
                "trace_id": outcome.bundle.trace_id,
                "output": outcome.delivered_output,
                "fallback_triggered": outcome.fallback_triggered,
                "hitl_escalated": outcome.bundle.hitl_escalated,
                "assurance_level": outcome.bundle.assurance_level,
                "cumulative_reward": outcome.pre_delivery_eval.cumulative_reward,
            },
            indent=2,
        )
    )
    return 0


def cmd_benchmark(args: argparse.Namespace, registry: AgentRegistry) -> int:
    plugin = _resolve_plugin(registry, args.agent_id)
    bundle = plugin.load_bundle(args.version, None)
    if args.mock:
        bundle = _with_mock_routing(bundle)
    tasks = load_benchmark_tasks(plugin.datasets_dir / f"{args.dataset}.jsonl")
    if args.limit:
        tasks = tasks[: args.limit]
    store = _get_store(args)
    gateway = _build_gateway(args, force_mock=args.mock)
    v_reg = plugin.build_verifier_registry(gateway, bundle)
    engine = VerifierEngine(v_reg, trace_store=store)
    gate = OnlineGateMiddleware(engine, store)
    runner = VarianceBenchmarkRunner(engine, store, max_concurrency=args.concurrency)
    executor = plugin.create_offline_executor(gateway, gate)

    report = asyncio.run(
        runner.run_suite(
            suite_name=args.dataset,
            agent_bundle=bundle,
            tasks=tasks,
            adapter_factory=lambda: plugin.create_adapter(bundle, args.backend),
            execute_agent=executor,
            trials_per_task=args.trials,
        )
    )
    print(report.model_dump_json(indent=2))
    return 0


def cmd_fix(args: argparse.Namespace, registry: AgentRegistry) -> int:
    plugin = _resolve_plugin(registry, args.agent_id)
    versions_dir = Path(args.versions_dir) if args.versions_dir else (plugin.agent_dir / "versions")
    bundle = plugin.load_bundle(args.version, versions_dir if args.versions_dir else None)
    if args.mock:
        bundle = _with_mock_routing(bundle)
    train_tasks = load_benchmark_tasks(plugin.datasets_dir / "train.jsonl")
    val_tasks = load_benchmark_tasks(plugin.datasets_dir / "val.jsonl")
    if args.train_limit:
        train_tasks = train_tasks[: args.train_limit]
    if args.val_limit:
        val_tasks = val_tasks[: args.val_limit]

    store = _get_store(args)
    gateway = _build_gateway(args, force_mock=args.mock)
    v_reg = plugin.build_verifier_registry(gateway, bundle)
    engine = VerifierEngine(v_reg, trace_store=store)
    gate = OnlineGateMiddleware(engine, store)
    runner = VarianceBenchmarkRunner(engine, store, max_concurrency=args.concurrency)
    loop = FixerOptimizationLoop(
        benchmark_runner=runner,
        tool_registry=plugin.build_fixer_registry(),
        llm_gateway=gateway,
        trace_store=store,
    )
    executor = plugin.create_offline_executor(gateway, gate)

    report = asyncio.run(
        loop.run(
            baseline_bundle=bundle,
            versions_dir=versions_dir,
            candidates_dir=Path(args.candidates_dir) if args.candidates_dir else None,
            train_tasks=train_tasks,
            val_tasks=val_tasks,
            adapter_factory=lambda: plugin.create_adapter(bundle, args.backend or "local_hash"),
            execute_agent=executor,
            trials_per_task=args.trials,
            interleaving_seed=args.seed,
            measure_aa_noise=args.measure_aa,
            auto_promote=args.auto_promote,
            actor_id=args.actor,
            max_concurrency=args.concurrency,
            resume_run_id=args.resume_run_id,
        )
    )
    print(
        json.dumps(
            {
                "run_id": report.run_id,
                "agent_id": plugin.agent_id,
                "verdict": report.promotion.verdict,
                "power_status": report.promotion.power_status,
                "validity_status": report.promotion.validity_status,
                "reward_delta": report.promotion.reward_delta,
                "ci_90": [report.promotion.ci_lower_90, report.promotion.ci_upper_90],
                "candidate_dir": report.candidate_dir,
                "promoted_version": report.promoted_version,
                "audit_report_path": report.audit_report_path,
            },
            indent=2,
        )
    )
    return EXIT_CODE_BY_VERDICT[report.promotion.verdict]


def cmd_ci_gate(args: argparse.Namespace, registry: AgentRegistry) -> int:
    """Run Tier 1 (offline cassette/mock) or Tier 2 (live N=3 + cost cap) CI promotion gate."""
    plugin = _resolve_plugin(registry, args.agent_id)
    baseline = plugin.load_bundle(args.baseline_version, None)
    candidate = (
        AgentBundle.from_dir(Path(args.candidate_dir))
        if args.candidate_dir
        else baseline.model_copy(deep=True)
    )
    is_t1 = args.tier == "t1"
    use_mock = is_t1 and not args.cassette_dir
    if use_mock:
        baseline = _with_mock_routing(baseline)
        candidate = _with_mock_routing(candidate)

    val_tasks = load_benchmark_tasks(plugin.datasets_dir / "val.jsonl")
    if args.limit:
        val_tasks = val_tasks[: args.limit]

    store = _get_store(args)
    gateway = _build_gateway(args, force_mock=use_mock)
    v_reg = plugin.build_verifier_registry(gateway, baseline)
    engine = VerifierEngine(v_reg, trace_store=store)
    gate = OnlineGateMiddleware(engine, store)
    runner = VarianceBenchmarkRunner(engine, store, max_concurrency=args.concurrency)
    executor = plugin.create_offline_executor(gateway, gate)
    trials = args.trials or (1 if is_t1 else 3)

    if args.candidate_dir:
        val_base, val_cand = asyncio.run(
            runner.run_interleaved_ab(
                suite_name=f"ci_{args.tier}",
                baseline_bundle=baseline,
                candidate_bundle=candidate,
                tasks=val_tasks,
                adapter_factory=lambda: plugin.create_adapter(baseline, "local_hash"),
                execute_agent=executor,
                trials_per_task=trials,
                seed=args.seed,
            )
        )
        aa_cal = store.get_aa_calibration(
            agent_id=plugin.agent_id,
            evaluator_digest=baseline.protected_digest,
            judge_model=baseline.manifest.model_routing.cross_model_judge_model,
        )
        decision = evaluate_statistical_gate_v2(
            baseline, candidate, val_base, val_cand, aa_calibration=aa_cal, bootstrap_seed=args.seed
        )
        verdict = decision.verdict
        exit_code = EXIT_CODE_BY_VERDICT[verdict]
        summary_md = (
            f"### CI Gate `{args.tier.upper()}` — `{plugin.agent_id}`\n\n"
            f"- **Verdict:** `{verdict.upper()}` (exit code `{exit_code}`)\n"
            f"- **Validity / Power:** `{decision.validity_status}` / `{decision.power_status}` "
            f"(`{decision.paired_task_count}` tasks)\n"
            f"- **Reward Delta:** `{decision.reward_delta:+.4f}` "
            f"(90% CI `[{decision.ci_lower_90:+.4f}, {decision.ci_upper_90:+.4f}]`)\n"
            f"- **Evaluator Digest:** `{baseline.protected_digest[:16]}`\n"
            f"- **LLM Spend:** `${gateway.total_cost_usd:.4f}`\n"
        )
    else:
        # Active-version smoke validation (no candidate diff): verify active bundle runs cleanly
        report = asyncio.run(
            runner.run_suite(
                suite_name=f"ci_{args.tier}",
                agent_bundle=baseline,
                tasks=val_tasks,
                adapter_factory=lambda: plugin.create_adapter(baseline, "local_hash"),
                execute_agent=executor,
                trials_per_task=trials,
            )
        )
        total_trials = max(1, len(val_tasks) * trials)
        invalid_rate = report.invalidated_trials / float(total_trials)
        if invalid_rate > baseline.protected_policy.gate_policy.max_invalid_trial_rate:
            verdict = "inconclusive"
            exit_code = 3
        elif report.mean_reward < args.min_reward:
            verdict = "reject"
            exit_code = 2
        else:
            verdict = "promote"
            exit_code = 0
        summary_md = (
            f"### CI Gate `{args.tier.upper()}` — `{plugin.agent_id}` (`{baseline.manifest.version}`)\n\n"
            f"- **Verdict:** `{verdict.upper()}` (exit code `{exit_code}`)\n"
            f"- **Mean Reward:** `{report.mean_reward:.4f}` (min threshold `{args.min_reward:.2f}`)\n"
            f"- **Invalid Trial Rate:** `{invalid_rate:.1%}` ({report.invalidated_trials}/{total_trials})\n"
            f"- **Bundle Digest:** `{report.bundle_digest[:16]}` | **Evaluator Digest:** `{report.evaluator_digest[:16]}`\n"
            f"- **LLM Spend:** `${gateway.total_cost_usd:.4f}`\n"
        )

    if args.output_md:
        out_path = Path(args.output_md)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(summary_md, encoding="utf-8")

    print(summary_md)
    return exit_code


def cmd_aa_check(args: argparse.Namespace, registry: AgentRegistry) -> int:
    plugin = _resolve_plugin(registry, args.agent_id)
    bundle = plugin.load_bundle(args.version, None)
    if args.mock:
        bundle = _with_mock_routing(bundle)
    tasks = load_benchmark_tasks(plugin.datasets_dir / "val.jsonl")
    if args.limit:
        tasks = tasks[: args.limit]
    store = _get_store(args)
    gateway = _build_gateway(args, force_mock=args.mock)
    v_reg = plugin.build_verifier_registry(gateway, bundle)
    engine = VerifierEngine(v_reg, trace_store=store)
    gate = OnlineGateMiddleware(engine, store)
    runner = VarianceBenchmarkRunner(engine, store, max_concurrency=args.concurrency)
    executor = plugin.create_offline_executor(gateway, gate)

    rec = asyncio.run(
        runner.run_aa_calibration(
            baseline_bundle=bundle,
            tasks=tasks,
            adapter_factory=lambda: plugin.create_adapter(bundle, args.backend or "local_hash"),
            execute_agent=executor,
            trials_per_task=args.trials,
            seed=args.seed,
        )
    )
    print(rec.model_dump_json(indent=2))
    return 0


def cmd_drift_check(args: argparse.Namespace, registry: AgentRegistry) -> int:
    plugin = _resolve_plugin(registry, args.agent_id)
    bundle = plugin.load_bundle("active", None)
    if args.mock:
        bundle = _with_mock_routing(bundle)
    tasks = load_benchmark_tasks(plugin.datasets_dir / "val.jsonl")
    if args.limit:
        tasks = tasks[: args.limit]
    store = _get_store(args)
    gateway = _build_gateway(args, force_mock=args.mock)
    v_reg = plugin.build_verifier_registry(gateway, bundle)
    engine = VerifierEngine(v_reg, trace_store=store)
    gate = OnlineGateMiddleware(engine, store)
    runner = VarianceBenchmarkRunner(engine, store, max_concurrency=args.concurrency)
    executor = plugin.create_offline_executor(gateway, gate)

    report = asyncio.run(
        runner.run_suite(
            suite_name="nightly_drift",
            agent_bundle=bundle,
            tasks=tasks,
            adapter_factory=lambda: plugin.create_adapter(bundle, args.backend or "local_hash"),
            execute_agent=executor,
            trials_per_task=args.trials,
        )
    )
    drifted = report.mean_reward < args.min_reward
    print(
        json.dumps(
            {
                "agent_id": plugin.agent_id,
                "active_version": bundle.manifest.version,
                "mean_reward": report.mean_reward,
                "min_reward_threshold": args.min_reward,
                "drift_detected": drifted,
                "evaluator_digest": report.evaluator_digest,
            },
            indent=2,
        )
    )
    return 2 if drifted else 0


def cmd_rollback(args: argparse.Namespace, registry: AgentRegistry) -> int:
    plugin = _resolve_plugin(registry, args.agent_id)
    store = _get_store(args)
    vreg = VersionRegistry(plugin.agent_dir)
    prev = vreg.resolve_active_version()
    target = vreg.rollback(
        args.target_version,
        actor_id=args.actor,
        reason=args.reason,
        trace_store=store,
    )
    print(
        json.dumps(
            {
                "agent_id": plugin.agent_id,
                "previous_version": prev,
                "active_version": target,
                "actor": args.actor,
                "reason": args.reason,
            },
            indent=2,
        )
    )
    return 0


def cmd_verify_audit_chain(args: argparse.Namespace, _registry: AgentRegistry) -> int:
    store = _get_store(args)
    result = asyncio.run(store.averify_audit_chain())
    print(json.dumps(result.model_dump(mode="json"), indent=2))
    return 0 if result.valid else 2


def cmd_ingest(args: argparse.Namespace, registry: AgentRegistry) -> int:
    plugin = _resolve_plugin(registry, args.agent_id)
    bundle = plugin.load_bundle(args.version, None)
    if plugin.ingest is None:
        print(
            json.dumps(
                {
                    "agent_id": plugin.agent_id,
                    "status": "no_op",
                    "message": f"Agent '{plugin.agent_id}' does not require corpus ingestion.",
                },
                indent=2,
            )
        )
        return 0
    result = plugin.ingest(bundle, args.backend, args.persist_dir)
    print(json.dumps(result, indent=2))
    return 0


def cmd_regressions(args: argparse.Namespace, registry: AgentRegistry) -> int:
    plugin = _resolve_plugin(registry, args.agent_id)
    store = _get_store(args)

    if args.review_id and args.decision:
        reviewed = asyncio.run(
            store.areview_regression_candidate(
                args.review_id,
                reviewer_id=args.actor,
                decision=args.decision,
                notes=args.notes,
            )
        )
        print(json.dumps({"reviewed": reviewed.model_dump(mode="json")}, indent=2))
        return 0

    if args.promote_id:
        target = plugin.datasets_dir / f"{args.split}.jsonl"
        try:
            promoted = asyncio.run(
                store.apromote_regression_candidate_to_jsonl(
                    args.promote_id, target, actor_id=args.actor
                )
            )
        except PermissionError as exc:
            print(json.dumps({"error": str(exc)}, indent=2))
            return 2
        print(
            json.dumps(
                {"promoted": promoted.model_dump(mode="json"), "target_jsonl": str(target)},
                indent=2,
            )
        )
        return 0

    cands = asyncio.run(store.alist_regression_candidates(include_promoted=args.all))
    filtered = [c for c in cands if c.agent_id == plugin.agent_id]
    print(
        json.dumps(
            {
                "agent_id": plugin.agent_id,
                "count": len(filtered),
                "candidates": [c.model_dump(mode="json") for c in filtered],
            },
            indent=2,
        )
    )
    return 0


def cmd_calibrate(args: argparse.Namespace, registry: AgentRegistry) -> int:
    plugin = _resolve_plugin(registry, args.agent_id)
    store = _get_store(args)

    if args.audit_id and args.scores:
        scores_map = json.loads(args.scores)
        updated = asyncio.run(
            store.arecord_human_calibration(
                args.audit_id,
                human_scores=scores_map,
                reviewer_notes=args.notes,
                actor_id=args.actor,
            )
        )
        all_items = [
            it
            for it in asyncio.run(store.alist_calibration_items(status=None))
            if it.agent_id == plugin.agent_id
        ]
        analytics = compute_calibration_analytics(
            all_items, mae_tolerance=args.mae_tolerance, min_labels=args.min_labels
        )
        print(
            json.dumps(
                {
                    "item": serialize_for_blind_review(updated, viewer_id=args.actor),
                    "analytics": analytics.model_dump(mode="json"),
                },
                indent=2,
            )
        )
        return 0

    all_items = [
        it
        for it in asyncio.run(store.alist_calibration_items(status=None))
        if it.agent_id == plugin.agent_id
    ]
    shown = (
        [it for it in all_items if it.status == args.status]
        if args.status
        else all_items
    )
    analytics = compute_calibration_analytics(
        all_items, mae_tolerance=args.mae_tolerance, min_labels=args.min_labels
    )
    print(
        json.dumps(
            {
                "agent_id": plugin.agent_id,
                "items": [serialize_for_blind_review(it, viewer_id=args.actor) for it in shown],
                "analytics": analytics.model_dump(mode="json"),
            },
            indent=2,
        )
    )
    return 3 if (args.fail_on_unverified and analytics.unverified_verifiers) else 0


def cmd_promote(args: argparse.Namespace, registry: AgentRegistry) -> int:
    plugin = _resolve_plugin(registry, args.agent_id)
    store = _get_store(args)
    agent_dir = Path(args.agent_dir) if args.agent_dir else plugin.agent_dir
    vreg = VersionRegistry(agent_dir)
    cand_dir = (vreg.candidates_dir / args.candidate_run_id).resolve()
    if cand_dir.parent != vreg.candidates_dir.resolve() or not cand_dir.exists():
        print(json.dumps({"error": f"Candidate '{args.candidate_run_id}' not found."}, indent=2))
        return 2

    baseline = vreg.load_version("active")
    candidate = AgentBundle.from_dir(cand_dir)
    if candidate.protected_digest != baseline.protected_digest:
        print(
            json.dumps(
                {
                    "verdict": "reject",
                    "tampering_detected": True,
                    "error": "Candidate protected policy/evaluator digest differs from active baseline.",
                },
                indent=2,
            )
        )
        return 2

    rep_path = cand_dir / "fixer_report.json"
    if rep_path.exists():
        report = FixerRunReport.model_validate_json(rep_path.read_text(encoding="utf-8"))
        promo = report.promotion
        if promo.tampering_detected or promo.verdict == "reject":
            print(
                json.dumps(
                    {
                        "verdict": "reject",
                        "candidate_run_id": args.candidate_run_id,
                        "reasons": promo.reasons,
                    },
                    indent=2,
                )
            )
            return 2
        if promo.verdict == "inconclusive" and not args.human_override:
            print(
                json.dumps(
                    {
                        "verdict": "inconclusive",
                        "candidate_run_id": args.candidate_run_id,
                        "requires_human_override": True,
                        "judge_unverified": promo.judge_unverified,
                        "reasons": promo.reasons,
                    },
                    indent=2,
                )
            )
            return 3
    elif not args.human_override:
        print(
            json.dumps(
                {
                    "verdict": "inconclusive",
                    "error": "Candidate lacks fixer_report.json; pass --human-override with --reason.",
                },
                indent=2,
            )
        )
        return 3

    new_ver = vreg.promote_candidate(
        cand_dir,
        actor_id=args.actor,
        reason=args.reason,
        human_override=args.human_override,
        trace_store=store,
    )
    print(
        json.dumps(
            {
                "verdict": "promote",
                "agent_id": plugin.agent_id,
                "candidate_run_id": args.candidate_run_id,
                "promoted_version": new_ver,
                "approved_by": args.actor,
                "human_override": args.human_override,
                "reason": args.reason,
            },
            indent=2,
        )
    )
    return 0


def cmd_ingest_traces(args: argparse.Namespace, _registry: AgentRegistry) -> int:
    store = build_trace_store_from_env(args.store_dir)
    ingestor = TraceIngestor(trace_store=store)
    batch = asyncio.run(
        ingestor.ingest_trace_file(
            args.file_path,
            tenant_id=args.tenant,
            preferred_profile=args.profile,
        )
    )
    print(
        json.dumps(
            {
                "tenant_id": args.tenant,
                "ingested_count": len(batch.bundles),
                "skipped_duplicates": batch.skipped_duplicates,
                "sampled_metadata_only": batch.sampled_metadata_only,
                "trace_ids": [b.trace_id for b in batch.bundles],
                "fidelity": batch.fidelity.model_dump(mode="json") if batch.fidelity else None,
            },
            indent=2,
        )
    )
    return 0


def cmd_capability(args: argparse.Namespace, registry: AgentRegistry) -> int:
    try:
        plugin = registry.get(args.agent_id)
    except KeyError:
        plugin = None
    store = build_trace_store_from_env(args.store_dir)
    traces = store.list_traces(limit=10)
    has_traces = any(t.agent_id == args.agent_id for t in traces) or (plugin is not None)
    cap = assess_agent_capability(
        args.agent_id,
        has_traces=has_traces,
        has_verifier_specs=plugin is not None,
        has_bundle_repo=plugin is not None,
        has_environment_adapter=plugin is not None,
        has_datasets=plugin is not None and plugin.datasets_dir.exists(),
    )
    print(json.dumps(cap.model_dump(mode="json"), indent=2))
    return 0


def cmd_verify_pack(args: argparse.Namespace, _registry: AgentRegistry) -> int:
    raw = Path(args.pack_path).read_text(encoding="utf-8")
    valid, errors = verify_evidence_pack(raw)
    print(json.dumps({"valid": valid, "errors": errors, "pack_path": args.pack_path}, indent=2))
    return 0 if valid else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentctl",
        description=(
            "Registry-driven Enterprise Agent Evaluation & Governance CLI. "
            "Supports both `agentctl <agent> <cmd>` and `agentctl <cmd> <agent>`."
        ),
    )
    parser.add_argument("--store-dir", default=None, help="Override TraceStore directory.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-agents", help="List all dynamically discovered AgentPlugins.")
    p_list.set_defaults(func=cmd_list_agents)

    p_ing = sub.add_parser("ingest", help="Ingest corpus/knowledge artifacts for an agent.")
    p_ing.add_argument("agent_id")
    p_ing.add_argument("--version", default="active")
    p_ing.add_argument("--backend", default="local_hash")
    p_ing.add_argument("--persist-dir", default=None)
    p_ing.set_defaults(func=cmd_ingest)

    for run_name in ("run", "query"):
        p_run = sub.add_parser(run_name, help="Run an online gated turn against any registered agent.")
        p_run.add_argument("agent_id")
        p_run.add_argument("query")
        p_run.add_argument("--version", default="active")
        p_run.add_argument("--user-id", default="cli_operator")
        p_run.add_argument("--roles", default="internal")
        p_run.add_argument("--backend", default=None)
        p_run.add_argument("--mock", action="store_true")
        p_run.set_defaults(func=cmd_run)

    p_bench = sub.add_parser("benchmark", help="Run variance-aware offline benchmark.")
    p_bench.add_argument("agent_id")
    p_bench.add_argument("--version", default="active")
    p_bench.add_argument("--dataset", choices=["train", "val"], default="val")
    p_bench.add_argument("--trials", type=int, default=3)
    p_bench.add_argument("--limit", type=int, default=None)
    p_bench.add_argument("--backend", default="local_hash")
    p_bench.add_argument("--concurrency", type=int, default=4)
    p_bench.add_argument("--cassette-dir", default=None)
    p_bench.add_argument("--cassette-mode", choices=["replay", "record", "auto"], default="replay")
    p_bench.add_argument("--cost-cap-usd", type=float, default=None)
    p_bench.add_argument("--mock", action="store_true")
    p_bench.set_defaults(func=cmd_benchmark)

    p_fix = sub.add_parser("fix", help="Run Six-Step Fixer Loop (exit 0=promote, 2=reject, 3=inconclusive).")
    p_fix.add_argument("agent_id")
    p_fix.add_argument("--version", default="active")
    p_fix.add_argument("--trials", type=int, default=3)
    p_fix.add_argument("--train-limit", type=int, default=None)
    p_fix.add_argument("--val-limit", type=int, default=None)
    p_fix.add_argument("--backend", default="local_hash")
    p_fix.add_argument("--seed", type=int, default=42)
    p_fix.add_argument("--concurrency", type=int, default=4)
    p_fix.add_argument("--measure-aa", action="store_true")
    p_fix.add_argument("--auto-promote", action="store_true")
    p_fix.add_argument("--actor", default="agentctl")
    p_fix.add_argument("--versions-dir", default=None)
    p_fix.add_argument("--candidates-dir", default=None)
    p_fix.add_argument("--resume-run-id", default=None)
    p_fix.add_argument("--mock", action="store_true")
    p_fix.set_defaults(func=cmd_fix)

    p_reg = sub.add_parser("regressions", help="List, review, or promote captured regression candidates.")
    p_reg.add_argument("agent_id")
    p_reg.add_argument("--all", action="store_true")
    p_reg.add_argument("--review-id", default=None)
    p_reg.add_argument("--decision", choices=["approved", "rejected"], default=None)
    p_reg.add_argument("--promote-id", default=None)
    p_reg.add_argument("--split", choices=["failures", "train", "val"], default="failures")
    p_reg.add_argument("--actor", default="agentctl")
    p_reg.add_argument("--notes", default="")
    p_reg.set_defaults(func=cmd_regressions)

    p_cal = sub.add_parser("calibrate", help="Blind calibration queue, ternary scoring & MAE/kappa analytics.")
    p_cal.add_argument("agent_id")
    p_cal.add_argument("--status", choices=["pending", "reviewed"], default=None)
    p_cal.add_argument("--audit-id", default=None)
    p_cal.add_argument("--scores", default=None, help='JSON dict of ternary scores e.g. \'{"v1": 1.0}\'')
    p_cal.add_argument("--notes", default="")
    p_cal.add_argument("--actor", default="agentctl")
    p_cal.add_argument("--mae-tolerance", type=float, default=0.20)
    p_cal.add_argument("--min-labels", type=int, default=10)
    p_cal.add_argument("--fail-on-unverified", action="store_true")
    p_cal.set_defaults(func=cmd_calibrate)

    p_pro = sub.add_parser("promote", help="Gate-enforced candidate promotion (exit 0/2/3).")
    p_pro.add_argument("agent_id")
    p_pro.add_argument("candidate_run_id")
    p_pro.add_argument("--reason", default="Promoted via agentctl")
    p_pro.add_argument("--actor", default="agentctl")
    p_pro.add_argument("--human-override", action="store_true")
    p_pro.add_argument("--agent-dir", default=None)
    p_pro.set_defaults(func=cmd_promote)

    p_ci = sub.add_parser("ci-gate", help="Run tiered CI gate (T1 offline / T2 live) emitting exit 0/2/3.")
    p_ci.add_argument("agent_id")
    p_ci.add_argument("--tier", choices=["t1", "t2"], default="t1")
    p_ci.add_argument("--baseline-version", default="active")
    p_ci.add_argument("--candidate-dir", default=None)
    p_ci.add_argument("--trials", type=int, default=None)
    p_ci.add_argument("--limit", type=int, default=5)
    p_ci.add_argument("--min-reward", type=float, default=0.70)
    p_ci.add_argument("--seed", type=int, default=42)
    p_ci.add_argument("--concurrency", type=int, default=4)
    p_ci.add_argument("--cassette-dir", default=None)
    p_ci.add_argument("--cassette-mode", choices=["replay", "record", "auto"], default="replay")
    p_ci.add_argument("--cost-cap-usd", type=float, default=1.0)
    p_ci.add_argument("--output-md", default=None)
    p_ci.set_defaults(func=cmd_ci_gate)

    p_aa = sub.add_parser("aa-check", help="Run A/A noise floor calibration on active version.")
    p_aa.add_argument("agent_id")
    p_aa.add_argument("--version", default="active")
    p_aa.add_argument("--trials", type=int, default=2)
    p_aa.add_argument("--limit", type=int, default=10)
    p_aa.add_argument("--seed", type=int, default=101)
    p_aa.add_argument("--backend", default="local_hash")
    p_aa.add_argument("--concurrency", type=int, default=4)
    p_aa.add_argument("--cost-cap-usd", type=float, default=1.0)
    p_aa.add_argument("--mock", action="store_true")
    p_aa.set_defaults(func=cmd_aa_check)

    p_drift = sub.add_parser("drift-check", help="Run active-version drift check (exits 2 on drift).")
    p_drift.add_argument("agent_id")
    p_drift.add_argument("--min-reward", type=float, default=0.75)
    p_drift.add_argument("--trials", type=int, default=1)
    p_drift.add_argument("--limit", type=int, default=10)
    p_drift.add_argument("--backend", default="local_hash")
    p_drift.add_argument("--concurrency", type=int, default=4)
    p_drift.add_argument("--cost-cap-usd", type=float, default=1.0)
    p_drift.add_argument("--mock", action="store_true")
    p_drift.set_defaults(func=cmd_drift_check)

    p_rb = sub.add_parser("rollback", help="Roll back an agent's active.yaml alias.")
    p_rb.add_argument("agent_id")
    p_rb.add_argument("target_version")
    p_rb.add_argument("--reason", required=True)
    p_rb.add_argument("--actor", default="agentctl")
    p_rb.set_defaults(func=cmd_rollback)

    for ver_name in ("verify-audit", "verify-audit-chain"):
        p_ver = sub.add_parser(ver_name, help="Verify cryptographic hash chain of TraceStore.")
        p_ver.set_defaults(func=cmd_verify_audit_chain)

    p_ing_tr = sub.add_parser("ingest-traces", help="Import OTLP JSON/protobuf/JSONL exported trace files.")
    p_ing_tr.add_argument("file_path")
    p_ing_tr.add_argument("--tenant", default="default")
    p_ing_tr.add_argument("--profile", default=None)
    p_ing_tr.set_defaults(func=cmd_ingest_traces)

    p_cap = sub.add_parser("capability", help="Assess L0-L4 capability level for a registered agent.")
    p_cap.add_argument("agent_id")
    p_cap.set_defaults(func=cmd_capability)

    p_vp = sub.add_parser("verify-pack", help="Verify a signed Audit Evidence Pack JSON offline.")
    p_vp.add_argument("pack_path")
    p_vp.set_defaults(func=cmd_verify_pack)

    return parser


def _normalize_argv(argv: list[str], registry: AgentRegistry) -> list[str]:
    """Allow BOTH `agentctl <agent> <cmd> ...` (D6) and `agentctl <cmd> <agent> ...` (Wave A)."""
    # Lift global `--store-dir` from any position so users can pass it before OR after subcommands
    prefix: list[str] = []
    rest: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == "--store-dir" and i + 1 < len(argv):
            prefix.extend(["--store-dir", argv[i + 1]])
            i += 2
        elif argv[i].startswith("--store-dir="):
            prefix.append(argv[i])
            i += 1
        else:
            rest.append(argv[i])
            i += 1

    if len(rest) >= 2:
        first_canonical = AGENT_SHORT_ALIASES.get(rest[0], rest[0])
        second = rest[1]
        if second in AGENT_FIRST_COMMANDS and rest[0] not in AGENT_FIRST_COMMANDS:
            if second in {"verify-audit", "verify-audit-chain"}:
                return [*prefix, second, *rest[2:]]
            return [*prefix, second, first_canonical, *rest[2:]]
    return [*prefix, *rest]


def main(argv: list[str] | None = None, *, registry: AgentRegistry | None = None) -> int:
    reg = registry or AgentRegistry()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    normalized = _normalize_argv(raw_argv, reg)
    parser = build_parser()
    args = parser.parse_args(normalized)
    if getattr(args, "api_url", None):
        try:
            _get_api_bearer_token()
        except PermissionError as exc:
            print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
            return 1
    try:
        return args.func(args, reg)
    except KeyError as exc:
        print(json.dumps({"error": f"Unknown agent: {exc}"}, indent=2), file=sys.stderr)
        return 4
    except PermissionError as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
