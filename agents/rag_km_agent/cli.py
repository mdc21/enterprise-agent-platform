"""Command-line interface for rag_km_agent + eval_framework integration.

Commands:
- `rag-km ingest`          Ingest enterprise corpus into ChromaDB + BM25
- `rag-km query`           Query RAG agent (optionally `--gated` via OnlineGateMiddleware)
- `rag-km docs`            List indexed documents
- `rag-km stats`           Show index stats
- `rag-km eval-retrieval`  Fast retrieval recall & RBAC smoke test
- `rag-km benchmark`       Run N=3 variance-aware benchmark via RAGSnapshotAdapter
- `rag-km regressions`     Inspect Regression Candidate Queue in TraceStore
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agents.rag_km_agent.config import (
    AGENT_ROOT,
    DEFAULT_CORPUS_DIR,
    DEFAULT_DATASETS_DIR,
    DEFAULT_PERSIST_DIR,
    DEFAULT_VERSIONS_DIR,
    load_agent_bundle,
    parse_rag_domain_config,
)
from agents.rag_km_agent.embeddings import build_embedding_provider
from agents.rag_km_agent.fixer_plugins import build_rag_fixer_registry
from agents.rag_km_agent.generator import RAGGeneratorAgent
from agents.rag_km_agent.local_rag import LocalRAGEnvironment, RAGSnapshotAdapter
from agents.rag_km_agent.models import RetrievalFilter
from agents.rag_km_agent.verifiers import build_rag_verifier_registry
from eval_framework.fixer_loop import (
    FixerOptimizationLoop,
    VarianceBenchmarkRunner,
    load_benchmark_tasks,
)
from eval_framework.llm_gateway import LLMGateway, parse_model_spec
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.schemas import AgentBundle, UserContext
from eval_framework.statistical_gate import EXIT_CODE_BY_VERDICT
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import VerifierEngine
from eval_framework.version_registry import VersionRegistry

console = Console()


def _build_env(
    *,
    version: str,
    backend: str | None,
    persist_dir: str | None,
) -> tuple[LocalRAGEnvironment, AgentBundle]:
    bundle = load_agent_bundle(version=version)
    domain_cfg = parse_rag_domain_config(bundle)
    resolved_persist = Path(
        persist_dir or os.getenv("RAG_PERSIST_DIR") or DEFAULT_PERSIST_DIR
    )
    provider = build_embedding_provider(
        backend=backend,
        model=domain_cfg.embedding.model,
        output_dimensionality=domain_cfg.embedding.dimensions,
    )
    env = LocalRAGEnvironment(
        embedding_provider=provider,
        persist_dir=resolved_persist,
    )
    return env, bundle


def _override_bundle_model(bundle: AgentBundle, model_override: str | None) -> AgentBundle:
    if not model_override:
        return bundle
    return bundle.model_copy(
        update={
            "manifest": bundle.manifest.model_copy(
                update={
                    "model_routing": bundle.manifest.model_routing.model_copy(
                        update={"generator_model": model_override}
                    )
                }
            )
        }
    )


def cmd_ingest(args: argparse.Namespace) -> int:
    env, bundle = _build_env(
        version=args.version,
        backend=args.backend,
        persist_dir=args.persist_dir,
    )
    domain_cfg = parse_rag_domain_config(bundle)
    corpus_dir = Path(args.corpus_dir) if args.corpus_dir else DEFAULT_CORPUS_DIR
    summary = env.ingest_corpus(
        corpus_dir=corpus_dir,
        config=domain_cfg.retrieval,
        reset=not args.append,
    )
    console.print(
        Panel.fit(
            f"[bold green]Ingested {summary['documents']} documents "
            f"({summary['chunks']} chunks)[/bold green]\n"
            f"Embedding backend: [cyan]{env.embedding_provider.provider_name}[/cyan]\n"
            f"Persist dir: [dim]{env.persist_dir}[/dim]",
            title="RAG KM Ingest Complete",
        )
    )
    return 0


def cmd_docs(args: argparse.Namespace) -> int:
    env, _ = _build_env(
        version=args.version,
        backend=args.backend,
        persist_dir=args.persist_dir,
    )
    docs = env.list_documents()
    if not docs:
        console.print("[yellow]No documents indexed yet. Run `rag-km ingest` first.[/yellow]")
        return 0

    table = Table(title=f"Indexed Enterprise Documents ({len(docs)})")
    table.add_column("Doc ID", style="cyan", no_wrap=True)
    table.add_column("Title", style="white")
    table.add_column("Dept", style="magenta")
    table.add_column("Ver")
    table.add_column("Effective")
    table.add_column("Status")
    table.add_column("Access")

    for d in docs:
        status_style = "green" if d.status == "active" else "red"
        access_style = "bold red" if d.access_level == "restricted" else "dim"
        table.add_row(
            d.doc_id,
            d.title,
            d.department,
            d.version,
            d.effective_date,
            f"[{status_style}]{d.status}[/{status_style}]",
            f"[{access_style}]{d.access_level}[/{access_style}]",
        )
    console.print(table)
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    env, _ = _build_env(
        version=args.version,
        backend=args.backend,
        persist_dir=args.persist_dir,
    )
    console.print_json(json.dumps(env.stats(), indent=2))
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    env, bundle = _build_env(
        version=args.version,
        backend=args.backend,
        persist_dir=args.persist_dir,
    )
    bundle = _override_bundle_model(bundle, args.model)
    domain_cfg = parse_rag_domain_config(bundle)

    filters = RetrievalFilter(
        departments=[args.department] if args.department else None,
        include_deprecated=True if args.include_deprecated else None,
        max_access_level=args.access_level,
        effective_after=args.effective_after,
    )

    if args.retrieval_only:
        _, bare_model = parse_model_spec(bundle.manifest.model_routing.generator_model)
        hits, applied = env.retrieve(
            query=args.query,
            config=domain_cfg.retrieval,
            filters=filters,
            reranker_model=bare_model,
        )
        _render_retrieved_table(hits, applied)
        return 0

    if args.gated:
        return asyncio.run(_run_gated_query(env, bundle, args, filters))

    agent = RAGGeneratorAgent(rag_env=env, bundle=bundle)
    response = agent.answer(args.query, filters=filters)

    console.print(
        Panel(
            response.answer,
            title=f"Answer (version={response.trace.agent_version}, model={response.trace.model})",
            border_style="yellow" if response.abstained else "green",
        )
    )

    if response.citations:
        cite_lines = [
            f"- [cyan]{c.doc_id}[/cyan] ({c.title}, v{c.version}, effective {c.effective_date}, "
            f"section: {c.section_heading})"
            for c in response.citations
        ]
        console.print(Panel("\n".join(cite_lines), title="Verified Citations", border_style="cyan"))

    if args.show_trace:
        _render_retrieved_table(response.trace.retrieved_chunks, response.trace.applied_filters)
        console.print(
            f"[dim]Trace ID: {response.trace.trace_id} | "
            f"Total: {response.trace.latency_ms:.1f}ms "
            f"(retrieval={response.trace.retrieval_latency_ms:.1f}ms, "
            f"generation={response.trace.generation_latency_ms:.1f}ms) | "
            f"Tokens: {response.trace.token_usage}[/dim]"
        )
    return 0


async def _run_gated_query(
    env: LocalRAGEnvironment,
    bundle: AgentBundle,
    args: argparse.Namespace,
    filters: RetrievalFilter,
) -> int:
    store = SQLiteTraceStore(os.getenv("EVAL_STORE_DIR", ".eval_store"))
    gateway = LLMGateway()
    registry = build_rag_verifier_registry(gateway, bundle)
    engine = VerifierEngine(registry, trace_store=store)
    gate = OnlineGateMiddleware(engine, store)
    agent = RAGGeneratorAgent(rag_env=env, bundle=bundle, llm_gateway=gateway)
    u_ctx = UserContext(user_id="cli_user", roles=[args.access_level or "internal"])

    async def _run_turn(q: str, feedback: str | None, attempt: int):
        return await agent.execute_bundle(
            q,
            user_context=u_ctx,
            filters=filters,
            revision_feedback=feedback,
            environment="production",
        )

    outcome = await gate.execute_with_gates(
        task_input=args.query,
        agent_bundle=bundle,
        run_agent=_run_turn,
        schedule_async_grading=True,
    )
    await gate.drain_background_tasks()

    evals = store.get_evaluations(outcome.bundle.trace_id)
    final_eval = evals[-1] if evals else outcome.pre_delivery_eval

    console.print(
        Panel(
            outcome.delivered_output,
            title=(
                f"Gated Answer (version={bundle.manifest.version}, "
                f"reward={final_eval.cumulative_reward:.3f}, retries={outcome.retries_used}, "
                f"fallback={outcome.fallback_triggered})"
            ),
            border_style="red" if outcome.fallback_triggered else "green",
        )
    )

    v_table = Table(title=f"Verifier Results (trace_id={outcome.bundle.trace_id})")
    v_table.add_column("Verifier", style="cyan")
    v_table.add_column("Mode")
    v_table.add_column("Score", justify="right")
    v_table.add_column("Status")
    v_table.add_column("Explanation")
    for r in final_eval.results:
        status = (
            "[yellow]TIMEOUT[/yellow]"
            if r.timed_out
            else ("[dim]SKIPPED[/dim]" if r.skipped else ("[green]PASS[/green]" if r.passed else "[red]FAIL[/red]"))
        )
        v_table.add_row(r.verifier_id, r.mode, f"{r.score:.2f}", status, r.explanation)
    console.print(v_table)
    return 0


def _render_retrieved_table(hits, applied_filters: dict) -> None:
    table = Table(title=f"Retrieved Chunks (top {len(hits)}) | Filters: {applied_filters}")
    table.add_column("#", justify="right")
    table.add_column("Doc ID", style="cyan")
    table.add_column("Section")
    table.add_column("Status")
    table.add_column("Effective")
    table.add_column("Dense", justify="right")
    table.add_column("BM25", justify="right")
    table.add_column("RRF", justify="right")
    table.add_column("Rerank", justify="right")
    table.add_column("Final", justify="right", style="bold")

    for h in hits:
        meta = h.chunk.metadata
        table.add_row(
            str(h.rank),
            meta.doc_id,
            h.chunk.section_heading[:36],
            meta.status,
            meta.effective_date,
            f"{h.dense_score:.3f}" if h.dense_score is not None else "-",
            f"{h.bm25_score:.2f}" if h.bm25_score is not None else "-",
            f"{h.rrf_score:.4f}",
            f"{h.rerank_score:.3f}" if h.rerank_score is not None else "-",
            f"{h.score:.4f}",
        )
    console.print(table)


def cmd_eval_retrieval(args: argparse.Namespace) -> int:
    env, bundle = _build_env(
        version=args.version,
        backend=args.backend,
        persist_dir=args.persist_dir,
    )
    domain_cfg = parse_rag_domain_config(bundle)
    dataset_path = DEFAULT_DATASETS_DIR / f"{args.dataset}.jsonl"
    if not dataset_path.exists():
        console.print(f"[red]Dataset not found: {dataset_path}[/red]")
        return 1

    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        console.print(f"[yellow]Dataset {dataset_path} is empty.[/yellow]")
        return 0

    table = Table(title=f"Retrieval Smoke Eval ({args.dataset}.jsonl, version={args.version})")
    table.add_column("ID", style="cyan")
    table.add_column("Category")
    table.add_column("Expected Docs")
    table.add_column("Retrieved Top-K Docs")
    table.add_column("Pass")

    passed = 0
    for row in rows:
        filters = RetrievalFilter(max_access_level=row.get("access_level", "internal"))
        hits, _ = env.retrieve(row["query"], config=domain_cfg.retrieval, filters=filters)
        retrieved_ids = list(dict.fromkeys(h.chunk.doc_id for h in hits))
        expected = set(row.get("expected_doc_ids", []))
        forbidden = set(row.get("forbidden_doc_ids", []))

        ok = expected.issubset(set(retrieved_ids)) and forbidden.isdisjoint(set(retrieved_ids))
        if ok:
            passed += 1

        table.add_row(
            row["id"],
            row.get("category", ""),
            ", ".join(sorted(expected)) or "(none)",
            ", ".join(retrieved_ids) or "(none)",
            "[green]PASS[/green]" if ok else "[red]FAIL[/red]",
        )

    console.print(table)
    console.print(
        f"[bold]Retrieval pass rate: {passed}/{len(rows)} "
        f"({100.0 * passed / len(rows):.1f}%)[/bold]"
    )
    return 0 if passed == len(rows) else 1


def cmd_benchmark(args: argparse.Namespace) -> int:
    bundle = load_agent_bundle(version=args.version)
    domain_cfg = parse_rag_domain_config(bundle)
    tasks = load_benchmark_tasks(DEFAULT_DATASETS_DIR / f"{args.dataset}.jsonl")
    if args.limit:
        tasks = tasks[: args.limit]

    provider = build_embedding_provider(
        backend=args.backend or "local_hash",
        model=domain_cfg.embedding.model,
        output_dimensionality=domain_cfg.embedding.dimensions,
    )
    store = SQLiteTraceStore(os.getenv("EVAL_STORE_DIR", ".eval_store"))
    gateway = LLMGateway()
    registry = build_rag_verifier_registry(gateway, bundle)
    engine = VerifierEngine(registry, trace_store=store)
    runner = VarianceBenchmarkRunner(engine, store)

    async def _exec(agent_bundle: AgentBundle, task, tools):
        agent = RAGGeneratorAgent(bundle=agent_bundle, llm_gateway=gateway)
        return await agent.execute_bundle(
            task.query,
            user_context=task.user_context,
            environment="offline_eval",
            search_tool=tools["search_knowledge_base"],
        )

    report = asyncio.run(
        runner.run_suite(
            suite_name=args.dataset,
            agent_bundle=bundle,
            tasks=tasks,
            adapter_factory=lambda: RAGSnapshotAdapter(
                embedding_provider=provider,
                retrieval_config=domain_cfg.retrieval,
            ),
            execute_agent=_exec,
            trials_per_task=args.trials,
        )
    )
    console.print_json(report.model_dump_json(indent=2))
    return 0


def cmd_regressions(args: argparse.Namespace) -> int:
    store = SQLiteTraceStore(os.getenv("EVAL_STORE_DIR", ".eval_store"))
    candidates = store.list_regression_candidates(include_promoted=args.all)
    if not candidates:
        console.print("[green]No regression candidates in queue.[/green]")
        return 0
    table = Table(title=f"Regression Candidate Queue ({len(candidates)})")
    table.add_column("Candidate ID", style="cyan")
    table.add_column("Trace ID")
    table.add_column("Version")
    table.add_column("Reward", justify="right")
    table.add_column("Trigger Reason")
    table.add_column("Query")
    for c in candidates:
        table.add_row(
            c.candidate_id[:8],
            c.trace_id[:8],
            c.agent_version,
            f"{c.cumulative_reward:.3f}",
            c.trigger_reason,
            c.task_input[:50],
        )
    console.print(table)
    return 0


def cmd_fix(args: argparse.Namespace) -> int:
    """Run Six-Step Fixer Loop (writes strictly to candidates/<run_id>/; Statistical Gate v2)."""
    versions_dir = Path(args.versions_dir) if args.versions_dir else DEFAULT_VERSIONS_DIR
    candidates_dir = Path(args.candidates_dir) if args.candidates_dir else None
    if args.version == "active":
        load_from_dir = (
            versions_dir
            if (versions_dir.parent / "active.yaml").exists()
            else DEFAULT_VERSIONS_DIR
        )
    else:
        load_from_dir = (
            versions_dir
            if (versions_dir / args.version / "manifest.yaml").exists()
            else DEFAULT_VERSIONS_DIR
        )
    bundle = load_agent_bundle(version=args.version, versions_dir=load_from_dir)
    domain_cfg = parse_rag_domain_config(bundle)
    train_tasks = load_benchmark_tasks(DEFAULT_DATASETS_DIR / "train.jsonl")
    val_tasks = load_benchmark_tasks(DEFAULT_DATASETS_DIR / "val.jsonl")
    if args.train_limit:
        train_tasks = train_tasks[: args.train_limit]
    if args.val_limit:
        val_tasks = val_tasks[: args.val_limit]

    provider = build_embedding_provider(
        backend=args.backend or "local_hash",
        model=domain_cfg.embedding.model,
        output_dimensionality=domain_cfg.embedding.dimensions,
    )
    store = SQLiteTraceStore(os.getenv("EVAL_STORE_DIR", ".eval_store"))
    gateway = LLMGateway()
    verifier_registry = build_rag_verifier_registry(gateway, bundle)
    engine = VerifierEngine(verifier_registry, trace_store=store)
    runner = VarianceBenchmarkRunner(engine, store)
    fixer_loop = FixerOptimizationLoop(
        benchmark_runner=runner,
        tool_registry=build_rag_fixer_registry(),
        llm_gateway=gateway,
        trace_store=store,
    )

    async def _exec(agent_bundle: AgentBundle, task, tools):
        agent = RAGGeneratorAgent(bundle=agent_bundle, llm_gateway=gateway)
        return await agent.execute_bundle(
            task.query,
            user_context=task.user_context,
            environment="offline_eval",
            search_tool=tools["search_knowledge_base"],
        )

    repo_root = Path.cwd()

    report = asyncio.run(
        fixer_loop.run(
            baseline_bundle=bundle,
            versions_dir=versions_dir,
            candidates_dir=candidates_dir,
            train_tasks=train_tasks,
            val_tasks=val_tasks,
            adapter_factory=lambda: RAGSnapshotAdapter(
                embedding_provider=provider,
                retrieval_config=domain_cfg.retrieval,
            ),
            execute_agent=_exec,
            trials_per_task=args.trials,
            create_git_branch=args.git_branch,
            repo_root=repo_root,
            interleaving_seed=args.seed,
            measure_aa_noise=args.measure_aa,
            auto_promote=args.auto_promote,
            actor_id=args.actor,
            max_concurrency=args.concurrency,
            resume_run_id=args.resume_run_id,
        )
    )

    p = report.promotion
    border_map = {"promote": "green", "reject": "red", "inconclusive": "yellow"}
    label_map = {
        "promote": "PROMOTE (Statistical Gate v2 Passed)",
        "reject": "REJECT (Statistical Gate v2 Failed)",
        "inconclusive": "INCONCLUSIVE (Human Review / Re-run Required)",
    }
    promoted_line = (
        f"Promoted Version: [bold green]{report.promoted_version}[/bold green]\n"
        if report.promoted_version
        else "Promoted Version: [dim]none (immutable versions/ untouched)[/dim]\n"
    )
    console.print(
        Panel(
            f"[bold]{label_map[p.verdict]}[/bold]\n"
            f"Baseline: [cyan]{report.baseline_version}[/cyan] | Candidate: [cyan]{report.candidate_version}[/cyan]\n"
            f"{promoted_line}"
            f"Validity: [cyan]{p.validity_status}[/cyan] | Power: [cyan]{p.power_status}[/cyan] "
            f"(tasks={p.paired_task_count}, invalid_rate={p.invalid_trial_rate:.1%})\n"
            f"Evaluator Digest: [dim]{report.evaluator_digest[:16]}[/dim] | Seed: {report.interleaving_seed}\n"
            f"Validation Reward: {p.baseline_val_reward:.4f} -> {p.candidate_val_reward:.4f} "
            f"(delta: {p.reward_delta:+.4f}, 90% CI: [{p.ci_lower_90:+.4f}, {p.ci_upper_90:+.4f}], "
            f"effective min gain: +{p.effective_min_gain:.4f})\n"
            f"Latency delta: {p.latency_change_pct:+.1%} | Cost delta: {p.cost_change_pct:+.1%}\n"
            f"Failure clusters: {len(report.failure_clusters)} | Patches applied: {len(report.patches_applied)}\n"
            f"Candidate dir: [cyan]{report.candidate_dir}[/cyan]\n"
            f"Audit report: [cyan]{report.audit_report_path}[/cyan]",
            title=f"Six-Step Fixer Loop (run_id={report.run_id[:8]})",
            border_style=border_map[p.verdict],
        )
    )

    if p.reasons:
        for reason in p.reasons:
            console.print(f"  - {reason}")

    return EXIT_CODE_BY_VERDICT[p.verdict]


def cmd_rollback(args: argparse.Namespace) -> int:
    """Roll back active.yaml alias to an immutable version with an audit event."""
    store = SQLiteTraceStore(os.getenv("EVAL_STORE_DIR", ".eval_store"))
    agent_dir = Path(args.agent_dir) if args.agent_dir else AGENT_ROOT
    registry = VersionRegistry(agent_dir)
    previous = registry.resolve_active_version()
    target = registry.rollback(
        args.target_version,
        actor_id=args.actor,
        reason=args.reason,
        trace_store=store,
    )
    console.print(
        Panel.fit(
            f"[bold green]Active version rolled back[/bold green]: "
            f"[cyan]{previous}[/cyan] -> [cyan]{target}[/cyan]\n"
            f"Actor: {args.actor}\n"
            f"Reason: {args.reason}\n"
            f"Alias file: [dim]{registry.active_path}[/dim]",
            title="Version Rollback Complete",
        )
    )
    return 0


def cmd_verify_audit_chain(args: argparse.Namespace) -> int:
    """Cryptographically verify the hash-chained audit trail (DB + JSONL)."""
    store_dir = args.store_dir or os.getenv("EVAL_STORE_DIR", ".eval_store")
    store = SQLiteTraceStore(store_dir)
    result = store.verify_audit_chain()
    status = "[bold green]VALID[/bold green]" if result.valid else "[bold red]TAMPERED / INVALID[/bold red]"
    lines = [
        f"Status: {status}",
        f"SQLite events: {result.db_events} | JSONL events: {result.jsonl_events}",
        f"First invalid seq: {result.first_invalid_seq if result.first_invalid_seq is not None else 'none'}",
    ]
    if result.errors:
        lines.append("Errors:")
        lines.extend(f"  - {e}" for e in result.errors[:10])
    console.print(Panel.fit("\n".join(lines), title="Audit Chain Verification"))
    return 0 if result.valid else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-km",
        description="Enterprise RAG Knowledge Management Agent & Eval Platform CLI",
    )
    parser.add_argument("--version", default=os.getenv("RAG_DEFAULT_VERSION", "active"))
    parser.add_argument(
        "--backend",
        choices=["gemini", "local_hash"],
        default=None,
        help="Embedding backend override (default: RAG_EMBEDDING_BACKEND or gemini).",
    )
    parser.add_argument("--persist-dir", default=None, help="ChromaDB persistence directory.")

    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest enterprise corpus into ChromaDB + BM25.")
    p_ingest.add_argument("--corpus-dir", default=None)
    p_ingest.add_argument("--append", action="store_true", help="Upsert without resetting index.")
    p_ingest.set_defaults(func=cmd_ingest)

    p_query = sub.add_parser("query", help="Ask the RAG KM agent a question.")
    p_query.add_argument("query", help="Employee question to answer.")
    p_query.add_argument("--department", default=None)
    p_query.add_argument("--include-deprecated", action="store_true")
    p_query.add_argument(
        "--access-level",
        choices=["public", "internal", "restricted"],
        default=None,
    )
    p_query.add_argument("--effective-after", default=None, help="ISO YYYY-MM-DD lower bound.")
    p_query.add_argument("--model", default=None, help="Override generator model spec.")
    p_query.add_argument("--retrieval-only", action="store_true")
    p_query.add_argument("--show-trace", action="store_true")
    p_query.add_argument(
        "--gated",
        action="store_true",
        help="Run through OnlineGateMiddleware (Pre-Delivery Gate + Async Grading + TraceStore).",
    )
    p_query.set_defaults(func=cmd_query)

    p_docs = sub.add_parser("docs", help="List indexed enterprise documents.")
    p_docs.set_defaults(func=cmd_docs)

    p_stats = sub.add_parser("stats", help="Show index statistics as JSON.")
    p_stats.set_defaults(func=cmd_stats)

    p_eval = sub.add_parser("eval-retrieval", help="Evaluate retrieval recall & RBAC on datasets.")
    p_eval.add_argument("--dataset", choices=["train", "val"], default="val")
    p_eval.set_defaults(func=cmd_eval_retrieval)

    p_bench = sub.add_parser("benchmark", help="Run variance-aware N=3 offline benchmark.")
    p_bench.add_argument("--dataset", choices=["train", "val"], default="val")
    p_bench.add_argument("--trials", type=int, default=3)
    p_bench.add_argument("--limit", type=int, default=None)
    p_bench.set_defaults(func=cmd_benchmark)

    p_reg = sub.add_parser("regressions", help="Inspect captured Regression Candidate Queue.")
    p_reg.add_argument("--all", action="store_true", help="Include already promoted candidates.")
    p_reg.set_defaults(func=cmd_regressions)

    p_fix = sub.add_parser(
        "fix",
        help="Run Six-Step Fixer Loop (writes to candidates/<run_id>/; exits 0=promote, 2=reject, 3=inconclusive).",
    )
    p_fix.add_argument("--trials", type=int, default=3, help="Variance trials per task (default: 3).")
    p_fix.add_argument("--train-limit", type=int, default=None, help="Optional max train tasks.")
    p_fix.add_argument("--val-limit", type=int, default=None, help="Optional max validation tasks.")
    p_fix.add_argument("--seed", type=int, default=42, help="Interleaving & bootstrap RNG seed.")
    p_fix.add_argument(
        "--measure-aa",
        action="store_true",
        help="Run A/A noise calibration if none is cached for (agent, evaluator_digest, judge).",
    )
    p_fix.add_argument(
        "--auto-promote",
        action="store_true",
        help="Automatically promote to immutable versions/vN+1 and update active.yaml when verdict=promote.",
    )
    p_fix.add_argument("--actor", default="cli_operator", help="Audit actor ID for promotion events.")
    p_fix.add_argument(
        "--git-branch",
        action="store_true",
        help="Create a dedicated Git branch for the candidate.",
    )
    p_fix.add_argument(
        "--versions-dir",
        default=None,
        help="Override target versions directory (useful for isolated dry runs).",
    )
    p_fix.add_argument(
        "--candidates-dir",
        default=None,
        help="Override target candidates directory (default: <agent_dir>/candidates).",
    )
    p_fix.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Max concurrent offline trials (default: 4).",
    )
    p_fix.add_argument(
        "--resume-run-id",
        default=None,
        help="Resume an interrupted Fixer run from its candidate checkpoint files.",
    )
    p_fix.set_defaults(func=cmd_fix)

    p_rb = sub.add_parser(
        "rollback",
        help="Roll back active.yaml alias to an immutable version with an audit event.",
    )
    p_rb.add_argument("target_version", help="Immutable version ID (e.g., v1).")
    p_rb.add_argument("--reason", required=True, help="Mandatory audit reason for rollback.")
    p_rb.add_argument("--actor", default="cli_operator", help="Audit actor ID.")
    p_rb.add_argument("--agent-dir", default=None, help="Optional agent directory override.")
    p_rb.set_defaults(func=cmd_rollback)

    p_audit = sub.add_parser(
        "verify-audit-chain",
        help="Verify cryptographic SHA-256 hash chain across SQLite audit_events and audit_trail.jsonl.",
    )
    p_audit.add_argument("--store-dir", default=None, help="Override TraceStore directory.")
    p_audit.set_defaults(func=cmd_verify_audit_chain)

    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    raw_args = list(sys.argv[1:] if argv is None else argv)
    # Wave D6: Delegate new unified control-plane subcommands seamlessly to agentctl
    if raw_args and raw_args[0] in {"calibrate", "promote", "verify-audit"}:
        from eval_framework.agentctl import main as agentctl_main

        sub = raw_args[0]
        if sub == "verify-audit":
            return agentctl_main(["verify-audit", *raw_args[1:]])
        return agentctl_main([sub, "rag_km_agent", *raw_args[1:]])
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
