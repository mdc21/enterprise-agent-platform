"""Concurrent Load Baseline Benchmark for Online Gate Overhead (Phase 4 Exit Criterion).

Measures pure `OnlineGateMiddleware` overhead (Hook 1 `wrap_tools` + Hook 2 deterministic
verifiers + trace/eval persistence + async Stage 2 off-path) against ungated turns across
concurrency levels 1, 10, 25, and 50 using deterministic zero-latency mock turns.

Run:
    .venv/bin/python scripts/benchmark_gate_overhead.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from pathlib import Path
from typing import Any

from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.outbox import DurableOutboxSpool, OutboxTraceStore
from eval_framework.schemas import (
    AgentBundle,
    AgentManifest,
    ExecutionBundle,
    ModelRoutingConfig,
    ProtectedPolicyBundle,
    ToolPolicyConfig,
    UserContext,
    VerifierResult,
    VerifierSpec,
)
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import Verifier, VerifierEngine, VerifierRegistry


class _FastDetVerifier(Verifier):
    verifier_id = "citation_validity"
    kind = "deterministic"

    async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
        ok = "[DOC-1]" in bundle.output
        return VerifierResult(
            verifier_id=self.verifier_id,
            mode=spec.mode,
            score=1.0 if ok else 0.0,
            passed=ok,
            explanation="Verified citation.",
        )


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, round((pct / 100.0) * (len(sorted_vals) - 1)))
    return round(sorted_vals[idx], 3)


def _make_bundle() -> AgentBundle:
    return AgentBundle(
        manifest=AgentManifest(
            agent_id="load_bench_agent",
            version="v1",
            model_routing=ModelRoutingConfig(
                generator_model="mock/gen",
                fast_judge_model="mock/judge",
                cross_model_judge_model="mock/judge",
                fixer_model="mock/fixer",
                enforce_cross_model_isolation=False,
            ),
            calibration_sample_rate=0.0,
        ),
        verifiers=[
            VerifierSpec(
                verifier_id="citation_validity",
                mode="pre_delivery",
                kind="deterministic",
                weight=1.0,
                threshold=1.0,
            )
        ],
        protected_policy=ProtectedPolicyBundle(
            tool_policies={
                "lookup": ToolPolicyConfig(mutating=False, risk_level="low"),
                "write_note": ToolPolicyConfig(
                    mutating=True, risk_level="medium", required_roles=["employee"]
                ),
            }
        ),
    )


async def _run_scenario(
    *,
    mode: str,
    concurrency: int,
    total_requests: int,
    tmp_dir: Path,
) -> dict[str, Any]:
    bundle_cfg = _make_bundle()
    sq_store = SQLiteTraceStore(tmp_dir / f"store_{mode}_{concurrency}")
    if mode == "gated_outbox":
        spool = DurableOutboxSpool(tmp_dir / f"spool_{concurrency}", max_entries=5000)
        store = OutboxTraceStore(sq_store, spool)
    else:
        store = sq_store

    v_reg = VerifierRegistry()
    v_reg.register(_FastDetVerifier())
    engine = VerifierEngine(v_reg, trace_store=store)
    gate = OnlineGateMiddleware(engine, store)
    u_ctx = UserContext(user_id="load_u", roles=["employee"])
    sem = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []

    async def _one_request(idx: int) -> None:
        async with sem:
            t0 = time.perf_counter()
            if mode == "ungated":
                _ = ExecutionBundle(
                    agent_id="load_bench_agent",
                    agent_version="v1",
                    environment="production",
                    task_input=f"Request {idx}",
                    output="Policy answer [DOC-1]",
                    user_context=u_ctx,
                )
            else:
                async def _turn(q: str, _fb: str | None, _att: int) -> ExecutionBundle:
                    eb = ExecutionBundle(
                        agent_id="load_bench_agent",
                        agent_version="v1",
                        environment="production",
                        task_input=q,
                        user_context=u_ctx,
                    )
                    tools = gate.wrap_tools(
                        {"write_note": lambda note, **_kw: {"ok": True, "n": note}},
                        eb,
                        bundle_cfg,
                    )
                    await tools["write_note"](note=f"note-{idx}")
                    eb.output = "Policy answer [DOC-1]"
                    return eb

                await gate.execute_with_gates(
                    task_input=f"Request {idx}",
                    agent_bundle=bundle_cfg,
                    run_agent=_turn,
                    schedule_async_grading=False,
                )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    wall_t0 = time.perf_counter()
    await asyncio.gather(*[_one_request(i) for i in range(total_requests)])
    wall_s = max(1e-6, time.perf_counter() - wall_t0)
    latencies_ms.sort()

    return {
        "mode": mode,
        "concurrency": concurrency,
        "requests": total_requests,
        "throughput_rps": round(total_requests / wall_s, 1),
        "p50_ms": _percentile(latencies_ms, 50),
        "p95_ms": _percentile(latencies_ms, 95),
        "p99_ms": _percentile(latencies_ms, 99),
    }


async def run_baseline(
    concurrency_levels: tuple[int, ...] = (1, 10, 50),
    requests_per_level: int = 100,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    overhead_by_concurrency: dict[str, dict[str, float]] = {}
    with tempfile.TemporaryDirectory(prefix="eval_load_bench_") as tmp:
        tmp_dir = Path(tmp)
        for conc in concurrency_levels:
            ungated_row: dict[str, Any] | None = None
            sqlite_row: dict[str, Any] | None = None
            for mode in ("ungated", "gated_sqlite", "gated_outbox"):
                row = await _run_scenario(
                    mode=mode,
                    concurrency=conc,
                    total_requests=requests_per_level,
                    tmp_dir=tmp_dir,
                )
                results.append(row)
                if mode == "ungated":
                    ungated_row = row
                elif mode == "gated_sqlite":
                    sqlite_row = row
            if ungated_row and sqlite_row:
                overhead_by_concurrency[str(conc)] = {
                    "p50_overhead_ms": round(
                        max(0.0, sqlite_row["p50_ms"] - ungated_row["p50_ms"]), 3
                    ),
                    "p95_overhead_ms": round(
                        max(0.0, sqlite_row["p95_ms"] - ungated_row["p95_ms"]), 3
                    ),
                }
    return {
        "requests_per_level": requests_per_level,
        "concurrency_levels": list(concurrency_levels),
        "overhead_by_concurrency": overhead_by_concurrency,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure OnlineGateMiddleware overhead baseline.")
    parser.add_argument("--output", default="baseline.json", help="Output JSON path (default: baseline.json)")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 10, 50])
    parser.add_argument("--requests", type=int, default=100)
    args = parser.parse_args(argv)

    report = asyncio.run(
        run_baseline(
            concurrency_levels=tuple(args.concurrency),
            requests_per_level=args.requests,
        )
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
