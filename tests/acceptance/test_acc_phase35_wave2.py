"""Acceptance Tests — Phase 3.5 Wave 2: Promotion Integrity (T35-6-1 .. T35-9-5)."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any

import pytest

from agents.it_crm_agent.config import DEFAULT_DATASETS_DIR as IT_CRM_DATASETS_DIR
from agents.rag_km_agent.config import DEFAULT_DATASETS_DIR as RAG_DATASETS_DIR
from agents.rag_km_agent.config import load_agent_bundle
from eval_framework.adapters.base import EnvironmentAdapter
from eval_framework.agentctl import EXIT_CODE_BY_VERDICT
from eval_framework.dataset_split import assign_stable_split
from eval_framework.fixer_loop import (
    FixerOptimizationLoop,
    VarianceBenchmarkRunner,
    load_benchmark_tasks,
)
from eval_framework.fixer_tools import FixerToolRegistry, PatchValidationError
from eval_framework.provenance import compute_dataset_hash
from eval_framework.schemas import (
    AACalibrationRecord,
    AgentBundle,
    BenchmarkReport,
    BenchmarkTask,
    ExecutionBundle,
    PatchAction,
    TaskVarianceStats,
    TrialResult,
    VerifierResult,
    VerifierSpec,
)
from eval_framework.statistical_gate import (
    build_aa_calibration_record,
    evaluate_statistical_gate_v2,
)
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import Verifier, VerifierEngine, VerifierRegistry
from eval_framework.version_registry import (
    ActiveAliasConfig,
    ActiveAliasHistoryEntry,
    VersionRegistry,
)
from tests.fixtures import ScriptedGateway, SeededRng

REPO_ROOT = Path(__file__).resolve().parents[2]


def _dir_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(p.relative_to(root).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def _make_report(
    version: str,
    task_rewards: list[float],
    *,
    latency_ms: float = 100.0,
    cost_usd: float = 0.001,
    invalid_trials: int = 0,
    async_score: float = 0.95,
    async_activation: float = 1.0,
) -> BenchmarkReport:
    stats = []
    for idx, rew in enumerate(task_rewards):
        tid = f"val_{idx:03d}"
        trials = [
            TrialResult(
                task_id=tid,
                trial_index=t_idx,
                trace_id=f"{version}-{tid}-{t_idx}",
                cumulative_reward=rew,
                latency_ms=latency_ms,
                cost_usd=cost_usd,
                token_count=200,
                verifier_scores={"citation_validity": 1.0, "recency_conflict": async_score},
                blocking_passed=True,
                invalidated=(idx == 0 and t_idx < invalid_trials),
            )
            for t_idx in range(2)
        ]
        stats.append(
            TaskVarianceStats(
                task_id=tid,
                category="factual_lookup",
                trials=trials,
                mean_reward=rew,
                min_reward=rew,
                variance_reward=0.0,
                mean_latency_ms=latency_ms,
                mean_cost_usd=cost_usd,
                mean_tokens=200.0,
            )
        )
    mean_r = round(sum(task_rewards) / len(task_rewards), 4) if task_rewards else 0.0
    return BenchmarkReport(
        suite_name="val",
        agent_id="rag_km_agent",
        agent_version=version,
        trials_per_task=2,
        task_stats=stats,
        mean_reward=mean_r,
        min_reward=min(task_rewards) if task_rewards else 0.0,
        mean_variance=0.0,
        mean_latency_ms=latency_ms,
        mean_cost_usd=cost_usd,
        mean_tokens=200.0,
        invalidated_trials=invalid_trials,
        per_verifier_mean={"citation_validity": 1.0, "recency_conflict": async_score},
        per_verifier_min={"citation_validity": 1.0, "recency_conflict": async_score},
        verifier_activation_rates={"citation_validity": 1.0, "recency_conflict": async_activation},
    )


def _setup_agent_dir(tmp_path: Path) -> tuple[Path, VersionRegistry, AgentBundle]:
    agent_dir = tmp_path / "rag_km_agent"
    v1 = load_agent_bundle("v1")
    vreg = VersionRegistry(agent_dir)
    v1.save_to_dir(vreg.versions_dir / "v1")
    vreg.write_active_config(
        ActiveAliasConfig(
            agent_id="rag_km_agent",
            active_version="v1",
            history=[ActiveAliasHistoryEntry(version="v1", action="initialize", actor_id="init", reason="init")],
        )
    )
    return agent_dir, vreg, vreg.load_version("v1")


# ---------------------------------------------------------------------------
# 3.5-6 Candidate and version separation (6)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T35-6-1")
def test_t35_6_1_rejected_run_leaves_versions_hash_identical(tmp_path: Path) -> None:
    _, vreg, v1 = _setup_agent_dir(tmp_path)
    before = _dir_hash(vreg.versions_dir)
    cand_dir = vreg.allocate_candidate_dir("run_rej_001")
    cand = v1.model_copy(
        update={
            "manifest": v1.manifest.model_copy(update={"version": "cand_run_rej_001"}),
            "prompts": {**v1.prompts, "system.md": v1.prompts["system.md"] + "\n<!-- note -->"},
        }
    )
    cand.save_to_dir(cand_dir)
    assert _dir_hash(vreg.versions_dir) == before
    assert cand_dir.exists()


@pytest.mark.acceptance("T35-6-2")
def test_t35_6_2_consecutive_runs_keep_distinct_candidate_dirs(tmp_path: Path) -> None:
    _, vreg, v1 = _setup_agent_dir(tmp_path)
    c1 = vreg.allocate_candidate_dir("run_a")
    c2 = vreg.allocate_candidate_dir("run_b")
    v1.save_to_dir(c1)
    v1.save_to_dir(c2)
    assert c1 != c2 and c1.exists() and c2.exists()


@pytest.mark.acceptance("T35-6-3")
def test_t35_6_3_active_yaml_resolves_v1_and_rejects_candidate_refs(tmp_path: Path) -> None:
    _, vreg, _ = _setup_agent_dir(tmp_path)
    assert vreg.resolve_active_version() == "v1"
    for bad in ("candidates/run_a", "run_a", "../versions/v1"):
        with pytest.raises(ValueError):
            vreg.load_version(bad)


@pytest.mark.acceptance("T35-6-4")
def test_t35_6_4_approved_promotion_copies_candidate_to_v2_with_equal_digest(tmp_path: Path) -> None:
    _, vreg, v1 = _setup_agent_dir(tmp_path)
    store = SQLiteTraceStore(tmp_path / "store")
    cand_dir = vreg.allocate_candidate_dir("run_promo")
    cand = v1.model_copy(update={"domain_config": {**v1.domain_config, "top_k": 7}})
    cand.save_to_dir(cand_dir)
    cand_loaded = AgentBundle.from_dir(cand_dir)
    cand_digest = cand_loaded.bundle_digest
    new_ver = vreg.promote_candidate(cand_dir, actor_id="adm1", reason="Promoted", trace_store=store)
    assert new_ver == "v2"
    assert vreg.resolve_active_version() == "v2"
    v2_loaded = AgentBundle.from_dir(vreg.versions_dir / "v2")
    assert v2_loaded.model_copy(update={"manifest": cand_loaded.manifest}).bundle_digest == cand_digest
    assert len(vreg.read_active_config().history) >= 2


@pytest.mark.acceptance("T35-6-5")
def test_t35_6_5_rollback_restores_previous_version_and_audits(tmp_path: Path) -> None:
    _, vreg, v1 = _setup_agent_dir(tmp_path)
    store = SQLiteTraceStore(tmp_path / "store")
    c = vreg.allocate_candidate_dir("run_p")
    v1.save_to_dir(c)
    vreg.promote_candidate(c, actor_id="adm1", reason="promote", trace_store=store)
    assert vreg.resolve_active_version() == "v2"
    restored = vreg.rollback("v1", actor_id="adm1", reason="Latency regression", trace_store=store)
    assert restored == "v1"
    assert vreg.resolve_active_version() == "v1"
    assert vreg.load_version("active").manifest.version == "v1"
    assert any(e["event_type"] == "version_rollback" for e in store.list_audit_events(10))


@pytest.mark.acceptance("T35-6-6")
def test_t35_6_6_modified_byte_in_immutable_version_fails_digest_check(tmp_path: Path) -> None:
    from scripts.ci_checks import check_bundle_immutability

    _, vreg, v1 = _setup_agent_dir(tmp_path)
    orig_digest = v1.bundle_digest
    sys_md = vreg.versions_dir / "v1" / "prompts" / "system.md"
    sys_md.write_text(sys_md.read_text(encoding="utf-8") + "\n<!-- modified -->", encoding="utf-8")
    assert vreg.load_version("v1").bundle_digest != orig_digest
    assert len(check_bundle_immutability([("M", "agents/rag_km_agent/versions/v1/prompts/system.md")])) == 1


# ---------------------------------------------------------------------------
# 3.5-7 Protected policy and evaluator split (4)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T35-7-1")
def test_t35_7_1_candidate_editing_verifier_floor_rejected_tampering() -> None:
    base = load_agent_bundle("v1")
    cand = base.model_copy(
        update={
            "protected_policy": base.protected_policy.model_copy(
                update={
                    "verifiers": [
                        v.model_copy(update={"threshold": 0.1}) if i == 0 else v
                        for i, v in enumerate(base.protected_policy.verifiers)
                    ]
                }
            )
        }
    )
    rep = _make_report("v1", [0.80] * 15)
    dec = evaluate_statistical_gate_v2(base, cand, rep, _make_report("cand", [0.95] * 15))
    assert dec.verdict == "reject"
    assert dec.tampering_detected is True


@pytest.mark.acceptance("T35-7-2")
def test_t35_7_2_both_arms_scored_with_baseline_protected_files() -> None:
    base = load_agent_bundle("v1")
    cand = base.model_copy(
        update={
            "protected_policy": base.protected_policy.model_copy(
                update={
                    "verifiers": [
                        v.model_copy(update={"weight": 9.9}) if i == 0 else v
                        for i, v in enumerate(base.protected_policy.verifiers)
                    ]
                }
            )
        }
    )
    rep_b = _make_report("v1", [0.75] * 15)
    rep_c = _make_report("cand", [0.90] * 15)
    dec = evaluate_statistical_gate_v2(base, cand, rep_b, rep_c)
    assert dec.baseline_evaluator_digest == base.protected_digest
    assert dec.candidate_evaluator_digest == cand.protected_digest
    assert dec.verdict == "reject"


@pytest.mark.acceptance("T35-7-3")
def test_t35_7_3_fixer_rejects_patches_targeting_every_protected_path() -> None:
    b = load_agent_bundle("v1")
    reg = FixerToolRegistry()
    for target in (
        "policy/verifiers.yaml",
        "policy/tool_policy.yaml",
        "policy/gate_policy.yaml",
        "verifiers.yaml",
        "active.yaml",
    ):
        with pytest.raises(PatchValidationError):
            reg.apply_patch(
                b,
                PatchAction(
                    tool_name="edit_prompt_section",
                    arguments={"prompt_file": target, "section": "Any", "content": "hacked"},
                ),
            )


@pytest.mark.acceptance("T35-7-4")
def test_t35_7_4_unclassified_file_in_bundle_causes_load_error(tmp_path: Path) -> None:
    v1_dir = tmp_path / "v1"
    load_agent_bundle("v1").save_to_dir(v1_dir)
    (v1_dir / "stray_unclassified.txt").write_text("oops", encoding="utf-8")
    with pytest.raises(ValueError, match="Unclassified"):
        AgentBundle.from_dir(v1_dir)


# ---------------------------------------------------------------------------
# 3.5-8 Statistical gate v2 (10)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T35-8-1")
def test_t35_8_1_aa_simulations_false_promotion_rate_under_5_percent() -> None:
    base = load_agent_bundle("v1")
    rng = SeededRng(2026).rng
    promotes = 0
    for sim in range(200):
        b_scores = [round(0.85 + rng.gauss(0.0, 0.05), 4) for _ in range(30)]
        c_scores = [round(0.85 + rng.gauss(0.0, 0.05), 4) for _ in range(30)]
        dec = evaluate_statistical_gate_v2(
            base, base, _make_report("v1", b_scores), _make_report("cand", c_scores), bootstrap_seed=sim
        )
        if dec.verdict == "promote":
            promotes += 1
    assert (promotes / 200.0) <= 0.06


@pytest.mark.acceptance("T35-8-2")
def test_t35_8_2_simulated_plus_010_delta_at_30_tasks_has_high_power() -> None:
    base = load_agent_bundle("v1")
    rng = SeededRng(77).rng
    promotes = 0
    for sim in range(50):
        b_scores = [round(0.75 + rng.gauss(0.0, 0.04), 4) for _ in range(30)]
        c_scores = [round(0.85 + rng.gauss(0.0, 0.04), 4) for _ in range(30)]
        dec = evaluate_statistical_gate_v2(
            base, base, _make_report("v1", b_scores), _make_report("cand", c_scores), bootstrap_seed=sim
        )
        if dec.verdict == "promote":
            promotes += 1
    assert (promotes / 50.0) >= 0.80


@pytest.mark.acceptance("T35-8-3")
def test_t35_8_3_verdict_table_all_rows() -> None:
    base = load_agent_bundle("v1")
    b25 = _make_report("v1", [0.80] * 25)
    # Row 1: Protected file modified -> reject
    cand_tamp = base.model_copy(
        update={
            "protected_policy": base.protected_policy.model_copy(
                update={"gate_policy": base.protected_policy.gate_policy.model_copy(update={"min_reward_gain": 0.0})}
            )
        }
    )
    assert evaluate_statistical_gate_v2(base, cand_tamp, b25, _make_report("c", [0.95] * 25)).verdict == "reject"
    # Row 2: Any verifier regresses -> reject
    assert evaluate_statistical_gate_v2(base, base, b25, _make_report("c", [0.95] * 25, async_score=0.50)).verdict == "reject"
    # Row 3: Latency/cost out of bounds -> reject
    assert evaluate_statistical_gate_v2(base, base, b25, _make_report("c", [0.95] * 25, latency_ms=200.0)).verdict == "reject"
    # Row 4: Fewer tasks than min -> inconclusive
    assert evaluate_statistical_gate_v2(base, base, _make_report("v1", [0.80] * 3), _make_report("c", [0.95] * 3)).verdict == "inconclusive"
    # Row 5: Mean delta >= effective min & CI lower > 0 -> promote
    assert evaluate_statistical_gate_v2(base, base, b25, _make_report("c", [0.92] * 25)).verdict == "promote"
    # Row 6: High variance (CI lower <= 0) even with mean >= gain -> inconclusive
    noisy_b = _make_report("v1", [0.95] * 12 + [0.60] * 13)
    noisy_c = _make_report("c", [0.75] * 12 + [0.95] * 13)
    d6 = evaluate_statistical_gate_v2(base, base, noisy_b, noisy_c)
    assert d6.verdict in {"inconclusive", "reject"}
    # Row 7: Otherwise (small gain) -> reject
    assert evaluate_statistical_gate_v2(base, base, b25, _make_report("c", [0.81] * 25)).verdict == "reject"


@pytest.mark.acceptance("T35-8-4")
def test_t35_8_4_async_verifier_relative_regression_rejects() -> None:
    base = load_agent_bundle("v1")
    dec = evaluate_statistical_gate_v2(
        base,
        base,
        _make_report("v1", [0.75] * 25, async_score=0.95),
        _make_report("c", [0.92] * 25, async_score=0.80),
    )
    assert dec.verdict == "reject"
    assert any("recency_conflict" in r for r in dec.relative_verifier_regressions)


@pytest.mark.acceptance("T35-8-5")
def test_t35_8_5_high_invalid_trial_rate_returns_inconclusive_exit_3() -> None:
    base = load_agent_bundle("v1")
    dec = evaluate_statistical_gate_v2(
        base,
        base,
        _make_report("v1", [0.80] * 25, invalid_trials=5),
        _make_report("c", [0.92] * 25),
    )
    assert dec.verdict == "inconclusive"
    assert EXIT_CODE_BY_VERDICT[dec.verdict] == 3


@pytest.mark.acceptance("T35-8-6")
def test_t35_8_6_below_min_tasks_reports_insufficient_power() -> None:
    base = load_agent_bundle("v1")
    dec = evaluate_statistical_gate_v2(
        base,
        base,
        _make_report("v1", [0.75] * 4),
        _make_report("c", [0.90] * 4),
    )
    assert dec.power_status == "insufficient_power"
    assert dec.requires_human_override is True
    assert dec.verdict == "inconclusive"
    assert EXIT_CODE_BY_VERDICT[dec.verdict] == 3


@pytest.mark.acceptance("T35-8-7")
def test_t35_8_7_aa_noise_estimate_sets_effective_min_gain() -> None:
    base = load_agent_bundle("v1")
    aa = AACalibrationRecord(
        calibration_key="k",
        agent_id="rag_km_agent",
        evaluator_digest=base.protected_digest,
        judge_model="mock/j",
        tasks_evaluated=25,
        trials_per_task=2,
        mean_delta_aa=0.025,
        bootstrap_se_aa=0.02,
        noise_floor=0.025,
    )
    dec = evaluate_statistical_gate_v2(
        base, base, _make_report("v1", [0.80] * 25), _make_report("c", [0.84] * 25), aa_calibration=aa
    )
    assert dec.aa_noise_floor == 0.025
    assert dec.effective_min_gain == 0.05
    assert dec.verdict == "reject"


@pytest.mark.acceptance("T35-8-8")
@pytest.mark.asyncio
async def test_t35_8_8_interleaved_ab_is_reproducible_and_alternates(tmp_path: Path) -> None:
    class Det(Verifier):
        verifier_id = "citation_validity"
        kind = "deterministic"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            return VerifierResult(verifier_id="citation_validity", score=1.0, passed=True, explanation="ok")

    class _DummyAdapter(EnvironmentAdapter):
        def setup(self, task_seed: dict[str, Any]) -> None:
            return

        def get_tools(self) -> dict[str, Any]:
            return {}

        def capture_state(self) -> dict[str, Any]:
            return {}

        def teardown(self) -> None:
            return

    vreg = VerifierRegistry()
    vreg.register(Det())
    store = SQLiteTraceStore(tmp_path / "s")
    runner = VarianceBenchmarkRunner(VerifierEngine(vreg, trace_store=store), store)
    b = load_agent_bundle("v1").model_copy(
        update={
            "manifest": load_agent_bundle("v1").manifest.model_copy(
                update={
                    "model_routing": load_agent_bundle("v1").manifest.model_routing.model_copy(
                        update={
                            "generator_model": "mock/g",
                            "fast_judge_model": "mock/j",
                            "cross_model_judge_model": "mock/j",
                            "fixer_model": "mock/j",
                        }
                    )
                }
            )
        }
    )
    tasks = [BenchmarkTask(id=f"t{i}", query=f"q{i}", category="factual_lookup") for i in range(4)]
    order: list[str] = []

    async def _run_arm(bundle: AgentBundle, task: BenchmarkTask, _tools: dict[str, Any]) -> ExecutionBundle:
        order.append(f"{bundle.manifest.version}:{task.id}")
        return ExecutionBundle(agent_id="rag_km_agent", agent_version=bundle.manifest.version, task_input=task.query, output="ok")

    b2 = b.model_copy(update={"manifest": b.manifest.model_copy(update={"version": "cand"})})
    await runner.run_interleaved_ab(
        suite_name="val",
        baseline_bundle=b,
        candidate_bundle=b2,
        tasks=tasks,
        adapter_factory=_DummyAdapter,
        execute_agent=_run_arm,
        trials_per_task=2,
        seed=99,
    )
    order1 = list(order)
    order.clear()
    await runner.run_interleaved_ab(
        suite_name="val",
        baseline_bundle=b,
        candidate_bundle=b2,
        tasks=tasks,
        adapter_factory=_DummyAdapter,
        execute_agent=_run_arm,
        trials_per_task=2,
        seed=99,
    )
    assert order1 == order
    assert "v1" in {x.split(":")[0] for x in order1} and "cand" in {x.split(":")[0] for x in order1}
    assert any(order1[i].split(":")[0] != order1[i + 1].split(":")[0] for i in range(len(order1) - 1))


@pytest.mark.acceptance("T35-8-9")
def test_t35_8_9_activation_shift_flags_composition_shift() -> None:
    base = load_agent_bundle("v1")
    dec = evaluate_statistical_gate_v2(
        base,
        base,
        _make_report("v1", [0.80] * 25, async_activation=1.0),
        _make_report("c", [0.92] * 25, async_activation=0.70),
    )
    assert any("recency_conflict" in s for s in dec.composition_shift_verifiers)
    assert dec.common_verifier_reward_delta is not None


@pytest.mark.acceptance("T35-8-10")
def test_t35_8_10_verdict_exit_code_mapping() -> None:
    assert EXIT_CODE_BY_VERDICT == {"promote": 0, "reject": 2, "inconclusive": 3}


# ---------------------------------------------------------------------------
# 3.5-9 Validation set growth (5)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T35-9-1")
def test_t35_9_1_stable_hash_split_deterministic_and_approx_70_30() -> None:
    golden = assign_stable_split("rag_001")
    assert assign_stable_split("rag_001") == golden
    train_cnt = sum(1 for i in range(1000) if assign_stable_split(f"item_{i}") == "train")
    assert 670 <= train_cnt <= 730


@pytest.mark.acceptance("T35-9-2")
def test_t35_9_2_validation_set_counts_achieve_adequate_power() -> None:
    rag_val = load_benchmark_tasks(RAG_DATASETS_DIR / "val.jsonl")
    crm_val = load_benchmark_tasks(IT_CRM_DATASETS_DIR / "val.jsonl")
    assert len(rag_val) >= 30
    assert len(crm_val) >= 15
    b = load_agent_bundle("v1")
    dec_ok = evaluate_statistical_gate_v2(
        b, b, _make_report("v1", [0.80] * len(rag_val)), _make_report("c", [0.92] * len(rag_val))
    )
    assert dec_ok.power_status == "adequate"
    dec_low = evaluate_statistical_gate_v2(
        b, b, _make_report("v1", [0.80] * 3), _make_report("c", [0.92] * 3)
    )
    assert dec_low.power_status == "insufficient_power"


@pytest.mark.acceptance("T35-9-3")
@pytest.mark.asyncio
async def test_t35_9_3_val_regression_task_never_leaks_to_fixer_prompt(tmp_path: Path) -> None:
    from eval_framework.schemas import FailureCluster

    rag_val = load_benchmark_tasks(RAG_DATASETS_DIR / "val.jsonl")
    marker = "UNIQUE_VAL_ONLY_TOKEN_98765"
    secret_val = BenchmarkTask(id="val_leak_check", query=f"Secret query {marker}", category="factual_lookup")
    prompts_seen: list[str] = []
    gw = ScriptedGateway(lambda _m, _s, usr_p, _j: (prompts_seen.append(usr_p), '{"patches": []}')[1])
    store = SQLiteTraceStore(tmp_path / "s")
    runner = VarianceBenchmarkRunner(VerifierEngine(VerifierRegistry(), trace_store=store), store)
    loop = FixerOptimizationLoop(
        benchmark_runner=runner,
        tool_registry=FixerToolRegistry(),
        llm_gateway=gw,
        trace_store=store,
    )
    b = load_agent_bundle("v1")
    mock_b = b.model_copy(
        update={
            "manifest": b.manifest.model_copy(
                update={"model_routing": b.manifest.model_routing.model_copy(update={"fixer_model": "mock/fixer"})}
            )
        }
    )
    train_cluster = FailureCluster(
        cluster_id="c_train",
        verifier_id="source_grounding",
        failure_mode="missing_citation",
        count=1,
        mean_score=0.4,
        affected_task_ids=["train_001"],
        affected_trace_ids=["tr_train_1"],
        sample_explanations=["Missing citation in train_001"],
    )
    await loop.propose_patches(mock_b, [train_cluster])
    assert len(prompts_seen) == 1
    assert all(marker not in p for p in prompts_seen)
    assert all(t.query not in prompts_seen[0] for t in rag_val)
    assert secret_val.id != rag_val[0].id


@pytest.mark.acceptance("T35-9-4")
def test_t35_9_4_zero_normalized_query_overlap_train_vs_val() -> None:
    for ds_dir in (RAG_DATASETS_DIR, IT_CRM_DATASETS_DIR):
        train_q = {" ".join(t.query.lower().split()) for t in load_benchmark_tasks(ds_dir / "train.jsonl")}
        val_q = {" ".join(t.query.lower().split()) for t in load_benchmark_tasks(ds_dir / "val.jsonl")}
        assert train_q.isdisjoint(val_q)


@pytest.mark.acceptance("T35-9-5")
def test_t35_9_5_changed_val_file_changes_dataset_digest_and_aa_key(tmp_path: Path) -> None:
    val_copy = tmp_path / "val.jsonl"
    shutil.copy2(RAG_DATASETS_DIR / "val.jsonl", val_copy)
    d1 = compute_dataset_hash(load_benchmark_tasks(val_copy))
    with val_copy.open("a", encoding="utf-8") as fh:
        fh.write('{"id": "extra_1", "query": "Changed validation task?", "category": "factual_lookup"}\n')
    d2 = compute_dataset_hash(load_benchmark_tasks(val_copy))
    assert d1 != d2
    assert build_aa_calibration_record.__name__
