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

from eval_framework.cassettes import CassetteStore
from eval_framework.fixer_loop import (
    FixerOptimizationLoop,
    VarianceBenchmarkRunner,
    load_benchmark_tasks,
)
from eval_framework.llm_gateway import LLMGateway
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.registry import AgentPlugin, AgentRegistry
from eval_framework.schemas import AgentBundle, UserContext
from eval_framework.statistical_gate import (
    EXIT_CODE_BY_VERDICT,
    evaluate_statistical_gate_v2,
)
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import VerifierEngine
from eval_framework.version_registry import VersionRegistry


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


def _get_store(args: argparse.Namespace) -> SQLiteTraceStore:
    store_dir = getattr(args, "store_dir", None) or os.getenv("EVAL_STORE_DIR", ".eval_store")
    return SQLiteTraceStore(store_dir)


def _resolve_plugin(registry: AgentRegistry, agent_id: str) -> AgentPlugin:
    return registry.get(agent_id)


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
    result = store.verify_audit_chain()
    print(json.dumps(result.model_dump(mode="json"), indent=2))
    return 0 if result.valid else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentctl",
        description="Registry-driven Enterprise Agent Evaluation & Governance CLI",
    )
    parser.add_argument("--store-dir", default=None, help="Override TraceStore directory.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-agents", help="List all dynamically discovered AgentPlugins.")
    p_list.set_defaults(func=cmd_list_agents)

    p_run = sub.add_parser("run", help="Run an online gated turn against any registered agent.")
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

    p_ver = sub.add_parser("verify-audit-chain", help="Verify cryptographic hash chain of TraceStore.")
    p_ver.set_defaults(func=cmd_verify_audit_chain)

    return parser


def main(argv: list[str] | None = None, *, registry: AgentRegistry | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    reg = registry or AgentRegistry()
    return args.func(args, reg)


if __name__ == "__main__":
    sys.exit(main())
