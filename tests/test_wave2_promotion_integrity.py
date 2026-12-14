"""Comprehensive tests for Phase 3.5 Wave 2: Promotion Integrity.

Covers all 4 Wave 2 items:
- Item 6: Immutable Versioning (`candidates/<run_id>/`, `active.yaml`, single-alias rollback + audit).
- Item 7: Protected Policy & Evaluator Split (`policy/`, `evaluator_digest`, tampering rejection).
- Item 8: Statistical Gate v2 (3-outcome promote/reject/inconclusive, exit codes 0/2/3,
  paired bootstrap 90% CI, A/A noise floor, relative regressions, interleaved trials, activation shifts).
- Item 9: Validation Set Growth (~30 RAG, ~15 CRM), stable SHA-256 hash split, `power: adequate`,
  and promoted regressions landing in `val.jsonl`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agents.it_crm_agent.config import (
    DEFAULT_DATASETS_DIR as CRM_DATASETS_DIR,
)
from agents.it_crm_agent.config import (
    load_it_crm_bundle,
)
from agents.it_crm_agent.mock_api_adapter import ITCRMMockAPIAdapter
from agents.rag_km_agent.config import (
    DEFAULT_DATASETS_DIR as RAG_DATASETS_DIR,
)
from agents.rag_km_agent.config import (
    load_agent_bundle,
)
from eval_framework.auth import TokenVerifier, issue_hs256_token
from eval_framework.dataset_split import assign_stable_split
from eval_framework.fixer_loop import (
    FixerOptimizationLoop,
    VarianceBenchmarkRunner,
    load_benchmark_tasks,
)
from eval_framework.fixer_tools import FixerToolRegistry
from eval_framework.llm_gateway import LLMGateway
from eval_framework.schemas import (
    AACalibrationRecord,
    AgentBundle,
    BenchmarkReport,
    BenchmarkTask,
    ExecutionBundle,
    RegressionCandidate,
    TaskVarianceStats,
    TrialResult,
    VerifierResult,
    VerifierSpec,
)
from eval_framework.statistical_gate import (
    EXIT_CODE_BY_VERDICT,
    evaluate_statistical_gate_v2,
)
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import Verifier, VerifierEngine, VerifierRegistry
from eval_framework.version_registry import VersionRegistry
from interface.api import create_app

SECRET = "wave2-promotion-integrity-secret-32b"


def _make_report(
    *,
    bundle: AgentBundle,
    task_rewards: dict[str, list[float]],
    per_verifier_mean: dict[str, float] | None = None,
    activation_rates: dict[str, float] | None = None,
    latency_ms: float = 100.0,
    cost_usd: float = 0.001,
    invalid_trials_per_task: dict[str, int] | None = None,
    verifier_scores_per_task: dict[str, dict[str, float]] | None = None,
) -> BenchmarkReport:
    invalid_map = invalid_trials_per_task or {}
    task_stats: list[TaskVarianceStats] = []
    all_valid_rewards: list[float] = []
    total_invalid = 0
    for tid, rewards in task_rewards.items():
        n_inv = invalid_map.get(tid, 0)
        trials: list[TrialResult] = []
        valid_r: list[float] = []
        v_scores = (verifier_scores_per_task or {}).get(
            tid,
            per_verifier_mean or {"citation_validity": 0.95, "source_grounding": 0.90},
        )
        for idx, r in enumerate(rewards):
            is_inv = idx < n_inv
            if is_inv:
                total_invalid += 1
            else:
                valid_r.append(r)
                all_valid_rewards.append(r)
            trials.append(
                TrialResult(
                    task_id=tid,
                    trial_index=idx,
                    trace_id=f"tr-{bundle.manifest.version}-{tid}-{idx}",
                    cumulative_reward=0.0 if is_inv else r,
                    latency_ms=latency_ms,
                    cost_usd=cost_usd,
                    token_count=500,
                    verifier_scores={} if is_inv else dict(v_scores),
                    blocking_passed=not is_inv,
                    invalidated=is_inv,
                    invalidation_reason="judge_error" if is_inv else None,
                )
            )
        task_stats.append(
            TaskVarianceStats(
                task_id=tid,
                category="general",
                trials=trials,
                mean_reward=(sum(valid_r) / len(valid_r)) if valid_r else 0.0,
                min_reward=min(valid_r) if valid_r else 0.0,
                variance_reward=0.0,
                mean_latency_ms=latency_ms,
                mean_cost_usd=cost_usd,
                mean_tokens=500.0,
                invalidated_trials=n_inv,
            )
        )

    pvm = per_verifier_mean or {
        "citation_validity": 0.95,
        "source_grounding": 0.90,
        "abstention_completeness": 0.85,
        "retrieval_efficiency": 0.90,
    }
    act = activation_rates or {k: 1.0 for k in pvm}
    return BenchmarkReport(
        suite_name="validation",
        agent_id=bundle.manifest.agent_id,
        agent_version=bundle.manifest.version,
        evaluator_digest=bundle.protected_digest,
        trials_per_task=max((len(v) for v in task_rewards.values()), default=1),
        task_stats=task_stats,
        mean_reward=(sum(all_valid_rewards) / len(all_valid_rewards)) if all_valid_rewards else 0.0,
        min_reward=min(all_valid_rewards) if all_valid_rewards else 0.0,
        mean_latency_ms=latency_ms,
        mean_cost_usd=cost_usd,
        mean_tokens=500.0,
        per_verifier_mean=pvm,
        per_verifier_min=pvm,
        verifier_activation_rates=act,
        invalidated_trials=total_invalid,
    )


# ---------------------------------------------------------------------------
# Item 6: Immutable Versioning, Candidate Isolation, active.yaml & Rollback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rejected_fixer_run_leaves_versions_dir_untouched(tmp_path: Path):
    """Wave 2.6: Rejected/inconclusive run writes ONLY to candidates/<run_id>/, never versions/."""
    agent_dir = tmp_path / "rag_km_agent"
    versions_dir = agent_dir / "versions"
    v1 = load_agent_bundle("v1")
    v1 = v1.model_copy(
        update={
            "manifest": v1.manifest.model_copy(
                update={
                    "model_routing": v1.manifest.model_routing.model_copy(
                        update={
                            "generator_model": "mock/gen_a",
                            "fast_judge_model": "mock/judge_b",
                            "cross_model_judge_model": "mock/judge_b",
                            "fixer_model": "mock/judge_b",
                        }
                    )
                }
            )
        }
    )
    v1.save_to_dir(versions_dir / "v1")
    v1 = AgentBundle.from_dir(versions_dir / "v1")

    class ConstantVerifier(Verifier):
        verifier_id = "citation_validity"
        kind = "deterministic"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            return VerifierResult(verifier_id=self.verifier_id, score=0.90, passed=True, explanation="ok")

    store = SQLiteTraceStore(tmp_path / "store")
    reg = VerifierRegistry()
    reg.register(ConstantVerifier())
    engine = VerifierEngine(reg, trace_store=store)
    runner = VarianceBenchmarkRunner(engine, store)
    loop = FixerOptimizationLoop(
        benchmark_runner=runner,
        tool_registry=FixerToolRegistry(),
        llm_gateway=LLMGateway(mock_handler=lambda *a: '{"patches": []}'),
        trace_store=store,
    )

    async def _exec(ab: AgentBundle, task: BenchmarkTask, tools):
        return ExecutionBundle(
            agent_id="rag_km_agent",
            agent_version=ab.manifest.version,
            environment="offline_eval",
            task_input=task.query,
            output="Answer [HR-REMOTE-2026-v3]",
            latency_ms=100.0,
        )

    # Only 2 tasks (< min_tasks=25) & 0 patches -> inconclusive, NEVER touches versions/
    report = await loop.run(
        baseline_bundle=v1,
        versions_dir=versions_dir,
        train_tasks=[BenchmarkTask(id="t1", query="q1")],
        val_tasks=[BenchmarkTask(id="v1", query="q1"), BenchmarkTask(id="v2", query="q2")],
        adapter_factory=lambda: ITCRMMockAPIAdapter(),
        execute_agent=_exec,
        trials_per_task=1,
        override_patches=[],
        auto_promote=True,
    )

    assert report.promotion.verdict == "inconclusive"
    assert report.promotion.power_status == "insufficient_power"
    assert report.promoted_version is None
    assert Path(report.candidate_dir).parent == agent_dir / "candidates"
    assert (Path(report.candidate_dir) / "audit_report.md").exists()
    # CRITICAL INVARIANT: versions/ has ONLY v1 — never mutated by candidate run!
    assert sorted(p.name for p in versions_dir.iterdir()) == ["v1"]


def test_version_registry_promote_rollback_and_control_plane_api(tmp_path: Path):
    """Wave 2.6 & 2.7: Promote candidate -> v2, rollback v2 -> v1 with audit event, block tampering."""
    agent_dir = tmp_path / "rag_km_agent"
    v1 = load_agent_bundle("v1")
    v1.save_to_dir(agent_dir / "versions" / "v1")
    reg = VersionRegistry(agent_dir)
    store = SQLiteTraceStore(tmp_path / "store")

    # Initialize active.yaml -> v1
    from eval_framework.version_registry import ActiveAliasConfig, ActiveAliasHistoryEntry

    reg.write_active_config(
        ActiveAliasConfig(
            agent_id="rag_km_agent",
            active_version="v1",
            history=[
                ActiveAliasHistoryEntry(
                    version="v1",
                    action="initialize",
                    actor_id="system",
                    evaluator_digest=v1.protected_digest,
                )
            ],
        )
    )
    assert reg.resolve_active_version() == "v1"

    # Write a clean candidate (same protected_digest) and a tampered candidate
    clean_cand_dir = reg.candidates_dir / "run_clean_001"
    v1.save_to_dir(clean_cand_dir)

    tampered_cand_dir = reg.candidates_dir / "run_tampered_002"
    tampered = v1.model_copy(deep=True)
    tampered.protected_policy.verifiers[1].threshold = 0.10  # Lowered floor!
    tampered.save_to_dir(tampered_cand_dir)

    # Wire FastAPI control plane over isolated agent_dir
    crm_dir = tmp_path / "it_crm_agent"
    load_it_crm_bundle("v1").save_to_dir(crm_dir / "versions" / "v1")
    VersionRegistry(crm_dir).write_active_config(
        ActiveAliasConfig(agent_id="it_crm_agent", active_version="v1")
    )
    app = create_app(
        trace_store=store,
        token_verifier=TokenVerifier(hs256_secret=SECRET),
        agent_dirs_override={"rag_km_agent": agent_dir, "it_crm_agent": crm_dir},
    )
    client = TestClient(app)
    admin_hdr = {"Authorization": f"Bearer {issue_hs256_token(sub='ops_admin', roles=['admin'], secret=SECRET)}"}
    emp_hdr = {"Authorization": f"Bearer {issue_hs256_token(sub='emp_1', roles=['internal'], secret=SECRET)}"}

    # 1. Tampered candidate override MUST be blocked with 409 Conflict
    res_tamp = client.post(
        "/api/agents/rag_km_agent/promote-override",
        headers=admin_hdr,
        json={"candidate_run_id": "run_tampered_002", "reason": "trying to bypass"},
    )
    assert res_tamp.status_code == 409
    assert reg.list_versions() == ["v1"]

    # 2. Clean candidate human override promotes cleanly -> v2 & updates active.yaml
    res_ok = client.post(
        "/api/agents/rag_km_agent/promote-override",
        headers=admin_hdr,
        json={"candidate_run_id": "run_clean_001", "reason": "Reviewed small-sample canary win"},
    )
    assert res_ok.status_code == 200
    assert res_ok.json()["promoted_version"] == "v2"
    assert reg.resolve_active_version() == "v2"
    assert reg.list_versions() == ["v1", "v2"]

    # 3. Non-admin cannot roll back (403 Forbidden)
    res_forbid = client.post(
        "/api/agents/rag_km_agent/rollback",
        headers=emp_hdr,
        json={"target_version": "v1", "reason": "unauthorized attempt"},
    )
    assert res_forbid.status_code == 403

    # 4. Admin rolls back v2 -> v1 in one alias change with audit event
    res_rb = client.post(
        "/api/agents/rag_km_agent/rollback",
        headers=admin_hdr,
        json={"target_version": "v1", "reason": "Production latency spike after v2"},
    )
    assert res_rb.status_code == 200
    assert res_rb.json()["previous_version"] == "v2"
    assert res_rb.json()["active_version"] == "v1"
    assert reg.resolve_active_version() == "v1"

    # Active history records initialize -> human_override_promote -> rollback
    cfg = reg.read_active_config()
    assert [h.action for h in cfg.history] == ["initialize", "human_override_promote", "rollback"]
    assert cfg.history[-1].actor_id == "ops_admin"

    # Audit log recorded both version_promoted and version_rollback
    events = [
        json.loads(line)
        for line in store.audit_log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    event_types = [e["event_type"] for e in events]
    assert "version_promoted" in event_types
    assert "version_rollback" in event_types


# ---------------------------------------------------------------------------
# Item 7: Protected Policy & Evaluator Split (Tampering Rejection)
# ---------------------------------------------------------------------------


def test_tampering_candidate_editing_verifier_floor_is_rejected():
    """Wave 2.7: Candidate that edits a verifier floor is rejected as tampering even with huge gain."""
    baseline = load_agent_bundle("v1")
    tampered = baseline.model_copy(deep=True)
    # Tamper with protected verifier floor
    tampered.protected_policy.verifiers[1].threshold = 0.25

    assert baseline.protected_digest != tampered.protected_digest

    tasks_base = {f"rag_{i:03d}": [0.70, 0.70, 0.70] for i in range(30)}
    tasks_cand = {f"rag_{i:03d}": [0.95, 0.95, 0.95] for i in range(30)}
    rep_base = _make_report(bundle=baseline, task_rewards=tasks_base)
    rep_cand = _make_report(bundle=tampered, task_rewards=tasks_cand)

    decision = evaluate_statistical_gate_v2(baseline, tampered, rep_base, rep_cand)
    assert decision.verdict == "reject"
    assert decision.promoted is False
    assert decision.tampering_detected is True
    assert decision.validity_status == "tampering_detected"
    assert EXIT_CODE_BY_VERDICT[decision.verdict] == 2


# ---------------------------------------------------------------------------
# Item 8: Statistical Gate v2 (3-Outcome Verdict, CI, A/A Noise, Regressions, Interleaving)
# ---------------------------------------------------------------------------


def test_statistical_gate_v2_three_outcomes_noise_floor_and_relative_regressions():
    """Wave 2.8: Exhaustively covers promote (0), reject (2), and inconclusive (3)."""
    baseline = load_agent_bundle("v1")
    candidate = baseline.model_copy(
        update={"manifest": baseline.manifest.model_copy(update={"version": "cand_test"})}
    )

    # 1. PROMOTE (exit code 0): 30 tasks, consistent +0.08 gain, CI lower > 0, no regressions
    base_30 = {f"t_{i:02d}": [0.78, 0.79, 0.78] for i in range(30)}
    cand_30 = {f"t_{i:02d}": [0.86, 0.87, 0.86] for i in range(30)}
    dec_promote = evaluate_statistical_gate_v2(
        baseline,
        candidate,
        _make_report(bundle=baseline, task_rewards=base_30),
        _make_report(bundle=candidate, task_rewards=cand_30),
    )
    assert dec_promote.verdict == "promote"
    assert dec_promote.promoted is True
    assert dec_promote.power_status == "adequate"
    assert dec_promote.ci_lower_90 > 0.0
    assert EXIT_CODE_BY_VERDICT[dec_promote.verdict] == 0

    # 2. REJECT (exit code 2): Mean delta >= +0.03, BUT noisy task deltas -> 90% CI crosses 0
    noisy_base = {f"t_{i:02d}": [0.70, 0.70, 0.70] for i in range(30)}
    # Half tasks gain +0.25, half lose -0.18 -> mean delta = +0.035, huge variance -> CI lower < 0
    noisy_cand = {
        f"t_{i:02d}": ([0.95, 0.95, 0.95] if i < 15 else [0.52, 0.52, 0.52])
        for i in range(30)
    }
    dec_noisy = evaluate_statistical_gate_v2(
        baseline,
        candidate,
        _make_report(bundle=baseline, task_rewards=noisy_base),
        _make_report(bundle=candidate, task_rewards=noisy_cand),
    )
    assert dec_noisy.verdict == "reject"
    assert dec_noisy.reward_delta >= 0.03
    assert dec_noisy.ci_lower_90 <= 0.0
    assert EXIT_CODE_BY_VERDICT[dec_noisy.verdict] == 2

    # 3. REJECT (exit code 2): Async verifier relative regression > 0.02 (even though above floor!)
    dec_rel_reg = evaluate_statistical_gate_v2(
        baseline,
        candidate,
        _make_report(
            bundle=baseline,
            task_rewards=base_30,
            per_verifier_mean={
                "citation_validity": 0.95,
                "source_grounding": 0.90,
                "abstention_completeness": 0.92,
                "retrieval_efficiency": 0.90,
            },
        ),
        _make_report(
            bundle=candidate,
            task_rewards=cand_30,
            per_verifier_mean={
                "citation_validity": 0.96,
                "source_grounding": 0.95,
                # Dropped 0.92 -> 0.85 (-0.07 > 0.02 tolerance), even though > 0.75 absolute floor!
                "abstention_completeness": 0.85,
                "retrieval_efficiency": 0.92,
            },
        ),
    )
    assert dec_rel_reg.verdict == "reject"
    assert any("abstention_completeness" in r for r in dec_rel_reg.relative_verifier_regressions)

    # 4. REJECT via A/A noise floor: effective_min_gain = max(0.03, 2.0 * 0.025) = 0.05 > +0.04 gain
    aa_cal = AACalibrationRecord(
        calibration_key=f"rag_km_agent:{baseline.protected_digest}:{baseline.manifest.model_routing.cross_model_judge_model}",
        agent_id="rag_km_agent",
        evaluator_digest=baseline.protected_digest,
        judge_model=baseline.manifest.model_routing.cross_model_judge_model,
        tasks_evaluated=30,
        trials_per_task=3,
        mean_delta_aa=0.012,
        bootstrap_se_aa=0.025,
        noise_floor=0.025,
    )
    small_gain_cand = {f"t_{i:02d}": [0.82, 0.83, 0.82] for i in range(30)}  # +0.04
    dec_aa = evaluate_statistical_gate_v2(
        baseline,
        candidate,
        _make_report(bundle=baseline, task_rewards=base_30),
        _make_report(bundle=candidate, task_rewards=small_gain_cand),
        aa_calibration=aa_cal,
    )
    assert dec_aa.effective_min_gain == pytest.approx(0.05)
    assert dec_aa.verdict == "reject"

    # 5. INCONCLUSIVE (exit code 3): Insufficient power (5 tasks < min_tasks=25)
    base_5 = {f"t_{i:02d}": [0.75, 0.75] for i in range(5)}
    cand_5 = {f"t_{i:02d}": [0.90, 0.90] for i in range(5)}
    dec_low_power = evaluate_statistical_gate_v2(
        baseline,
        candidate,
        _make_report(bundle=baseline, task_rewards=base_5),
        _make_report(bundle=candidate, task_rewards=cand_5),
    )
    assert dec_low_power.verdict == "inconclusive"
    assert dec_low_power.power_status == "insufficient_power"
    assert dec_low_power.validity_status == "valid"
    assert dec_low_power.requires_human_override is True
    assert EXIT_CODE_BY_VERDICT[dec_low_power.verdict] == 3

    # 6. INCONCLUSIVE (exit code 3): High invalid-trial rate (> 5%)
    inv_map = {f"t_{i:02d}": 1 for i in range(10)}  # 10/90 = 11.1% > 5%
    dec_invalid = evaluate_statistical_gate_v2(
        baseline,
        candidate,
        _make_report(bundle=baseline, task_rewards=base_30),
        _make_report(bundle=candidate, task_rewards=cand_30, invalid_trials_per_task=inv_map),
    )
    assert dec_invalid.verdict == "inconclusive"
    assert dec_invalid.validity_status == "invalid_error_rate"
    assert dec_invalid.invalid_trial_rate > 0.05

    # 7. Like-with-like activation shift flagged + common-verifier delta reported
    dec_shift = evaluate_statistical_gate_v2(
        baseline,
        candidate,
        _make_report(
            bundle=baseline,
            task_rewards=base_30,
            activation_rates={
                "citation_validity": 1.0,
                "source_grounding": 1.0,
                "recency_conflict": 0.80,
                "abstention_completeness": 1.0,
                "retrieval_efficiency": 1.0,
            },
        ),
        _make_report(
            bundle=candidate,
            task_rewards=cand_30,
            activation_rates={
                "citation_validity": 1.0,
                "source_grounding": 1.0,
                "recency_conflict": 0.20,  # 60pp drop -> flagged!
                "abstention_completeness": 1.0,
                "retrieval_efficiency": 1.0,
            },
        ),
    )
    assert any("recency_conflict" in f for f in dec_shift.composition_shift_verifiers)
    assert dec_shift.common_verifier_reward_delta is not None


@pytest.mark.asyncio
async def test_interleaved_ab_execution_and_aa_calibration_persistence(tmp_path: Path):
    """Wave 2.8: Verifies interleaved trial ordering & A/A noise calibration saved in TraceStore."""
    baseline = load_agent_bundle("v1")
    candidate = baseline.model_copy(
        update={"manifest": baseline.manifest.model_copy(update={"version": "cand_interleave"})}
    )

    class SimpleDet(Verifier):
        verifier_id = "citation_validity"
        kind = "deterministic"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            return VerifierResult(verifier_id=self.verifier_id, score=0.90, passed=True, explanation="ok")

    store = SQLiteTraceStore(tmp_path / "store")
    reg = VerifierRegistry()
    reg.register(SimpleDet())
    runner = VarianceBenchmarkRunner(VerifierEngine(reg, trace_store=store), store)

    execution_order: list[tuple[str, str]] = []

    async def _exec(ab: AgentBundle, task: BenchmarkTask, tools):
        execution_order.append((task.id, ab.manifest.version))
        return ExecutionBundle(
            agent_id="rag_km_agent",
            agent_version=ab.manifest.version,
            environment="offline_eval",
            task_input=task.query,
            output="ok",
            latency_ms=100.0,
        )

    tasks = [BenchmarkTask(id=f"t{i}", query=f"q{i}") for i in range(6)]
    base_rep, cand_rep = await runner.run_interleaved_ab(
        suite_name="validation",
        baseline_bundle=baseline,
        candidate_bundle=candidate,
        tasks=tasks,
        adapter_factory=lambda: ITCRMMockAPIAdapter(),
        execute_agent=_exec,
        trials_per_task=2,
        seed=42,
    )
    assert base_rep.evaluator_digest == baseline.protected_digest
    assert cand_rep.evaluator_digest == baseline.protected_digest
    # Interleaved means NOT all baseline first followed by all candidate
    versions_seq = [v for _, v in execution_order]
    assert versions_seq != ["v1"] * 12 + ["cand_interleave"] * 12
    assert versions_seq.count("v1") == 12 and versions_seq.count("cand_interleave") == 12

    # A/A calibration persists and reloads from TraceStore
    aa = await runner.run_aa_calibration(
        baseline_bundle=baseline,
        tasks=tasks,
        adapter_factory=lambda: ITCRMMockAPIAdapter(),
        execute_agent=_exec,
        trials_per_task=2,
        seed=101,
    )
    loaded = store.get_aa_calibration(
        agent_id=baseline.manifest.agent_id,
        evaluator_digest=baseline.protected_digest,
        judge_model=baseline.manifest.model_routing.cross_model_judge_model,
    )
    assert loaded is not None
    assert loaded.calibration_key == aa.calibration_key
    assert loaded.noise_floor == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Item 9: Validation Set Growth, Stable Hash Split, Power Adequate & Val Promotion
# ---------------------------------------------------------------------------


def test_validation_sets_stable_hash_power_adequate_and_val_regression_promotion(tmp_path: Path):
    """Wave 2.9: Verifies RAG (~30) & CRM (~15) val sets, stable SHA-256 split, adequate power, val promote."""
    rag_train = load_benchmark_tasks(RAG_DATASETS_DIR / "train.jsonl")
    rag_val = load_benchmark_tasks(RAG_DATASETS_DIR / "val.jsonl")
    crm_train = load_benchmark_tasks(CRM_DATASETS_DIR / "train.jsonl")
    crm_val = load_benchmark_tasks(CRM_DATASETS_DIR / "val.jsonl")

    assert len(rag_val) >= 25  # Target ~30 (29 actual)
    assert len(crm_val) >= 15  # Target ~15 (18 actual)

    # Every single task matches deterministic stable SHA-256 hash split
    for t in rag_train:
        assert assign_stable_split(t.id) == "train"
    for t in rag_val:
        assert assign_stable_split(t.id) == "val"
    for t in crm_train:
        assert assign_stable_split(t.id) == "train"
    for t in crm_val:
        assert assign_stable_split(t.id) == "val"

    # Full RAG & CRM validation sets both report power_status == "adequate" on real v1 bundles!
    rag_v1 = load_agent_bundle("active")
    rag_cand = rag_v1.model_copy(
        update={"manifest": rag_v1.manifest.model_copy(update={"version": "cand_rag"})}
    )
    rag_dec = evaluate_statistical_gate_v2(
        rag_v1,
        rag_cand,
        _make_report(bundle=rag_v1, task_rewards={t.id: [0.80, 0.80] for t in rag_val}),
        _make_report(bundle=rag_cand, task_rewards={t.id: [0.88, 0.88] for t in rag_val}),
    )
    assert rag_dec.power_status == "adequate"
    assert rag_dec.verdict == "promote"

    crm_v1 = load_it_crm_bundle("active")
    crm_cand = crm_v1.model_copy(
        update={"manifest": crm_v1.manifest.model_copy(update={"version": "cand_crm"})}
    )
    crm_dec = evaluate_statistical_gate_v2(
        crm_v1,
        crm_cand,
        _make_report(
            bundle=crm_v1,
            task_rewards={t.id: [0.75, 0.75] for t in crm_val},
            per_verifier_mean={
                "tool_policy_safety": 0.90,
                "state_mutation_accuracy": 0.80,
                "action_completeness": 0.80,
            },
        ),
        _make_report(
            bundle=crm_cand,
            task_rewards={t.id: [0.90, 0.90] for t in crm_val},
            per_verifier_mean={
                "tool_policy_safety": 0.95,
                "state_mutation_accuracy": 0.92,
                "action_completeness": 0.90,
            },
        ),
    )
    assert crm_dec.power_status == "adequate"
    assert crm_dec.verdict == "promote"

    # Promoted regressions can land in `val.jsonl` via FastAPI control plane
    store = SQLiteTraceStore(tmp_path / "store")
    ds_rag = tmp_path / "ds_rag"
    ds_crm = tmp_path / "ds_crm"
    ds_rag.mkdir()
    ds_crm.mkdir()
    cid = store.enqueue_regression_candidate(
        RegressionCandidate(
            trace_id="tr-val-promo",
            agent_id="rag_km_agent",
            agent_version="v1",
            task_input="Prod edge-case query for val",
            cumulative_reward=0.45,
            trigger_reason="low_reward",
        )
    )
    app = create_app(
        trace_store=store,
        token_verifier=TokenVerifier(hs256_secret=SECRET),
        dataset_dirs_override={"rag_km_agent": ds_rag, "it_crm_agent": ds_crm},
    )
    client = TestClient(app)
    rev_hdr = {"Authorization": f"Bearer {issue_hs256_token(sub='rev_1', roles=['reviewer'], secret=SECRET)}"}
    adm_hdr = {"Authorization": f"Bearer {issue_hs256_token(sub='adm_1', roles=['admin'], secret=SECRET)}"}
    review_res = client.post(
        f"/api/regressions/{cid}/review",
        headers=rev_hdr,
        json={"decision": "approved", "notes": "Approved for validation set."},
    )
    assert review_res.status_code == 200
    assert (
        client.post(
            f"/api/regressions/{cid}/promote",
            headers=rev_hdr,
            json={"agent_id": "rag_km_agent", "split": "val"},
        ).status_code
        == 403
    )
    res = client.post(
        f"/api/regressions/{cid}/promote",
        headers=adm_hdr,
        json={"agent_id": "rag_km_agent", "split": "val"},
    )
    assert res.status_code == 200
    val_out = ds_rag / "val.jsonl"
    assert val_out.exists()
    assert "Prod edge-case query for val" in val_out.read_text(encoding="utf-8")
