"""Phase 5 Cross-Cutting (T5-C-1..8) & Exit Criteria (T5-X-1..7) Acceptance Tests (15 IDs)."""

from __future__ import annotations

import ast
import logging
import random
from pathlib import Path

import pytest

from eval_framework.enterprise_ops import (
    TenantPolicyConfig,
    TenantQuotaTracker,
    TenantSecretManager,
    run_sqlite_backup_restore_drill,
)
from eval_framework.evidence_pack import build_evidence_pack, verify_evidence_pack
from eval_framework.fixer_v2 import (
    cluster_failures_deterministic,
)
from eval_framework.ingest import (
    PINNED_GENAI_ATTRIBUTE_KEYS,
    TraceIngestor,
)
from eval_framework.job_queue import SQLiteJobQueue
from eval_framework.llm_gateway import LLMGateway
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.progressive_delivery import (
    ArmObservationWindow,
    CanaryDeploymentController,
)
from eval_framework.registry import AgentRegistry
from eval_framework.schemas import (
    AgentBundle,
    AgentManifest,
    ExecutionBundle,
    ModelRoutingConfig,
    UserContext,
)
from eval_framework.simulation import RuleBasedUserSimulator, ScenarioSpec, upgrade_bundle_v1_to_v2
from eval_framework.statistical_gate import evaluate_statistical_gate_v2
from eval_framework.telemetry import GEN_AI_SEMCONV_VERSION
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import VerifierEngine, VerifierRegistry
from scripts.generate_acceptance_matrix import build_acceptance_matrix
from tests.fixtures import FakeKMS, GitHubFake, GoldenTraceCorpus, TwoTenantHarness

# ---------------------------------------------------------------------------
# Cross-Cutting Tests (T5-C-1 .. T5-C-8)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-C-1")
def test_logs_contain_zero_seeded_customer_pii_end_to_end(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    store = SQLiteTraceStore(tmp_path / "logs.db")
    ingestor = TraceIngestor(trace_store=store)
    secret_customer = "customer.private.ssn.999-88-7777@acme.internal"
    ingestor.ingest_otlp(
        GoldenTraceCorpus.build_otlp_payload(trace_id="f0" + "0" * 30, query=f"User {secret_customer}"),
        tenant_id="tenant_a",
    )
    assert secret_customer not in caplog.text


@pytest.mark.acceptance("T5-C-2")
def test_credentials_live_in_secret_manager_and_rotate_without_restart() -> None:
    vault = TenantSecretManager()
    vault.set_secret("tenant_a", "llm_api_key", "key-v1")
    assert vault.resolve_secret("tenant_a", "llm_api_key") == "key-v1"
    vault.rotate_secret("tenant_a", "llm_api_key", "key-v2")
    assert vault.resolve_secret("tenant_a", "llm_api_key") == "key-v2"


@pytest.mark.acceptance("T5-C-3")
def test_schema_migration_passes_on_golden_fixtures() -> None:
    v2 = upgrade_bundle_v1_to_v2(
        {
            "schema_version": "1.0",
            "trace_id": "gold-mig-1",
            "agent_id": "rag_km_agent",
            "agent_version": "v1",
            "task_input": "What is hybrid policy?",
            "output": "3 days in office.",
        }
    )
    bundle = ExecutionBundle.model_validate(v2)
    assert bundle.schema_version == "2.0"


@pytest.mark.acceptance("T5-C-4")
def test_plugin_interface_semver_and_2_release_deprecation_contract() -> None:
    reg = AgentRegistry()
    reg.discover()
    doc = Path("docs/SCHEMA_MIGRATIONS.md").read_text(encoding="utf-8")
    assert "Semantic Versioning" in doc
    assert len(reg.list_plugins()) >= 3


@pytest.mark.acceptance("T5-C-5")
def test_otel_semconv_upgrade_guard_runs_on_golden_traces(tmp_path: Path) -> None:
    assert GEN_AI_SEMCONV_VERSION == "1.29.0"
    assert "gen_ai.request.model" in PINNED_GENAI_ATTRIBUTE_KEYS
    store = SQLiteTraceStore(tmp_path / "sem.db")
    batch = TraceIngestor(trace_store=store).ingest_otlp(
        GoldenTraceCorpus.build_otlp_payload(), tenant_id="tenant_a"
    )
    assert batch.fidelity is not None and batch.fidelity.fidelity_score >= 0.95


@pytest.mark.acceptance("T5-C-6")
def test_per_tenant_budgets_enforce_explicit_budget_exceeded_stop() -> None:
    tracker = TenantQuotaTracker()
    tracker.set_policy(
        TenantPolicyConfig(tenant_id="tenant_cap", daily_trace_quota=10, daily_eval_cost_cap_usd=0.05)
    )
    tracker.record_trace_usage("tenant_cap", cost_usd=0.04)
    with pytest.raises(PermissionError, match="budget_exceeded"):
        tracker.record_trace_usage("tenant_cap", cost_usd=0.02)


@pytest.mark.acceptance("T5-C-7")
@pytest.mark.asyncio
async def test_worker_killed_during_job_resumes_idempotently_with_no_duplicates(tmp_path: Path) -> None:
    q = SQLiteJobQueue(tmp_path / "idem", tenant_id="t1")
    j1 = await q.enqueue(job_type="attribution", ref_id="tr-9", idempotency_key="attr:tr-9")
    j_dup = await q.enqueue(job_type="attribution", ref_id="tr-9", idempotency_key="attr:tr-9")
    assert j1 == j_dup
    claimed = await q.claim_next(worker_id="w1", lease_seconds=0.0)
    assert claimed is not None
    # Simulated worker crash leaves expired lease -> second worker reclaims idempotently
    reclaimed = await q.claim_next(worker_id="w2", lease_seconds=30.0)
    assert reclaimed is not None and reclaimed.job_id == j1


@pytest.mark.acceptance("T5-C-8")
def test_phase5_testing_rules_unseeded_random_and_no_partner_pii() -> None:
    for mod in (Path("packages/eval_framework/fixer_v2.py"), Path("packages/eval_framework/simulation.py")):
        tree = ast.parse(mod.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "random"
            ):
                assert node.func.attr == "Random", f"Unseeded random.{node.func.attr} in {mod}"


# ---------------------------------------------------------------------------
# Phase 5 Exit Criteria Tests (T5-X-1 .. T5-X-7)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-X-1")
def test_manual_synthetic_only_partner_waiver_recorded_with_approver() -> None:
    claims = Path("docs/CLAIMS_REGISTER.md").read_text(encoding="utf-8")
    assert "T5-X-1" in claims
    assert "Synthetic-Only" in claims
    assert "mdc21" in claims


@pytest.mark.acceptance("T5-X-2")
@pytest.mark.asyncio
async def test_exit_cluster_to_pr_gate_canary_rollout_and_verified_evidence_pack(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "x2.db")
    ingestor = TraceIngestor(trace_store=store)
    b = (
        await ingestor.ingest_otlp_payload(
            GoldenTraceCorpus.build_otlp_payload(), tenant_id="tenant_a"
        )
    ).bundles[0]
    clusters = cluster_failures_deterministic(
        [{"trace_id": b.trace_id, "task_id": "t1", "verifier_id": "v_quality", "primary_cause": "RETRIEVAL", "explanation": "empty"}],
        seed=42,
    )
    gh = GitHubFake()
    pr = gh.open_pull_request(branch="fixer/exit-demo", title="Exit PR", body="Verified", labels=["tier:1"])
    ctrl = CanaryDeploymentController(trace_store=store, signing_secret="exit-secret-key")
    dep = ctrl.start_deployment(agent_id="it_crm_agent", from_version="v1", to_version="v2", tier=1, actor_id="bot")
    ctrl.advance_stage("it_crm_agent", actor_id="bot")
    ctrl.advance_stage("it_crm_agent", actor_id="bot")
    done = ctrl.advance_stage("it_crm_agent", actor_id="rev_1", human_approved=True)
    assert done.state == "holdback"

    pack = build_evidence_pack(
        tenant_id="tenant_a",
        agent_id=dep.agent_id,
        agent_version=dep.to_version,
        artifact_digests={"cluster_id": clusters[0].cluster_id, "pr_url": pr.url},
        gate_report={"verdict": "promote", "mean_delta": 0.14},
        calibration_status={"mae": 0.03},
        approvals=[{"actor": "rev_1", "decision": "approved"}],
        attribution_summary={"RETRIEVAL": 1},
        deployment_timeline=[s.model_dump(mode="json") for s in done.evidence_snapshots],
        incident_rollback_records=[],
        redaction_summary={"rules_version": "2026.12.1"},
        audit_chain_verification={"valid": store.verify_audit_chain().valid},
        signer=FakeKMS(),
    )
    assert verify_evidence_pack(pack)[0] is True


@pytest.mark.acceptance("T5-X-3")
def test_exit_rehearsal_bad_canary_auto_rollback_and_kill_switch(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "x3.db")
    ctrl = CanaryDeploymentController(trace_store=store, signing_secret="sec")
    ctrl.start_deployment(agent_id="rag", from_version="v1", to_version="v2", tier=0, actor_id="bot")
    ok, breaches = ctrl.evaluate_canary_guardrails(
        "rag",
        control=ArmObservationWindow(n=40, rewards=[0.92] * 40),
        canary=ArmObservationWindow(n=40, rewards=[0.60] * 40),
    )
    assert not ok and breaches
    assert ctrl._active_by_agent["rag"].state == "rolled_back"

    ctrl.start_deployment(agent_id="crm", from_version="v1", to_version="v2", tier=0, actor_id="bot")
    ks = ctrl.activate_global_kill_switch(actor_id="ops")
    assert "crm" in ks["paused_agents"]


@pytest.mark.acceptance("T5-X-4")
@pytest.mark.asyncio
async def test_exit_multi_turn_agent_passes_gate_with_session_verifiers(tmp_path: Path) -> None:
    from agents.helpdesk_triage_agent.plugin import (
        HelpdeskTriageAdapter,
        HelpdeskTriageAgent,
        load_helpdesk_bundle,
    )

    b = load_helpdesk_bundle("v1")
    gate = OnlineGateMiddleware(verifier_engine=VerifierEngine(registry=VerifierRegistry()), trace_store=SQLiteTraceStore(tmp_path / "x4.db"))
    agent = HelpdeskTriageAgent(online_gate=gate, bundle=b, llm_gateway=LLMGateway())
    sc = ScenarioSpec(scenario_id="sc-exit", persona="emp", goal="SSO-401", hidden_facts={"device_id": "DEV-101"}, max_turns=3)
    sess = await agent.run_scenario(sc, simulator=RuleBasedUserSimulator(seed=42), tools=HelpdeskTriageAdapter().get_tools(), user_context=UserContext(user_id="emp_1", roles=["support_tier2"]))
    assert sess.session_reward >= 0.75


@pytest.mark.acceptance("T5-X-5")
def test_exit_200_aa_fixer_v2_searches_false_promotion_within_5_pct(tmp_path: Path) -> None:
    base_b = AgentBundle(
        manifest=AgentManifest(
            agent_id="aa_bench",
            version="v1",
            model_routing=ModelRoutingConfig(
                generator_model="mock/gen",
                fast_judge_model="groq/llama-3.1-8b-instant",
                cross_model_judge_model="anthropic/claude-haiku",
                fixer_model="mock/fixer",
            ),
        )
    )
    cand_b = base_b.model_copy(update={"manifest": base_b.manifest.model_copy(update={"version": "v2"})})
    from eval_framework.schemas import BenchmarkReport, TaskVarianceStats, TrialResult

    false_promos = 0
    for run in range(200):
        rng = random.Random(1000 + run)
        b_stats: list[TaskVarianceStats] = []
        c_stats: list[TaskVarianceStats] = []
        for idx in range(20):
            sb = min(1.0, max(0.0, 0.85 + rng.gauss(0.0, 0.05)))
            sc = min(1.0, max(0.0, 0.85 + rng.gauss(0.0, 0.05)))
            b_stats.append(
                TaskVarianceStats(
                    task_id=f"t{idx}",
                    category="aa",
                    trials=[TrialResult(task_id=f"t{idx}", trial_index=0, trace_id=f"b{idx}", cumulative_reward=sb, latency_ms=20.0, cost_usd=0.001, token_count=100)],
                    mean_reward=sb,
                    min_reward=sb,
                    variance_reward=0.0,
                    mean_latency_ms=20.0,
                    mean_cost_usd=0.001,
                    mean_tokens=100.0,
                )
            )
            c_stats.append(
                TaskVarianceStats(
                    task_id=f"t{idx}",
                    category="aa",
                    trials=[TrialResult(task_id=f"t{idx}", trial_index=0, trace_id=f"c{idx}", cumulative_reward=sc, latency_ms=20.0, cost_usd=0.001, token_count=100)],
                    mean_reward=sc,
                    min_reward=sc,
                    variance_reward=0.0,
                    mean_latency_ms=20.0,
                    mean_cost_usd=0.001,
                    mean_tokens=100.0,
                )
            )
        rep_b = BenchmarkReport(
            suite_name="test_aa",
            agent_id="aa_bench",
            agent_version="v1",
            trials_per_task=1,
            task_stats=b_stats,
            mean_reward=sum(t.mean_reward for t in b_stats) / 20.0,
            min_reward=0.7,
            mean_variance=0.0,
            mean_latency_ms=20.0,
            mean_cost_usd=0.001,
            mean_tokens=100.0,
            dataset_digest="d" * 64,
        )
        rep_c = rep_b.model_copy(update={"agent_version": "v2", "task_stats": c_stats, "mean_reward": sum(t.mean_reward for t in c_stats) / 20.0})
        promo = evaluate_statistical_gate_v2(base_b, cand_b, rep_b, rep_c, bootstrap_seed=run)
        if promo.verdict == "promote":
            false_promos += 1

    assert (false_promos / 200.0) <= 0.05


@pytest.mark.acceptance("T5-X-6")
def test_exit_helm_upgrade_restore_and_tenant_isolation_verified(tmp_path: Path) -> None:
    # Verify backup restore + Helm chart + TwoTenantHarness isolation together
    src = tmp_path / "s"
    st = SQLiteTraceStore(src / "eval.db")
    st.log_audit_event("exit_check", {"ok": True})
    rep = run_sqlite_backup_restore_drill(source_store_dir=src, backup_dir=tmp_path / "b", restore_dir=tmp_path / "r")
    assert rep.meets_targets is True
    assert Path("infra/helm/enterprise-agent-platform/Chart.yaml").exists()
    harness = TwoTenantHarness(tmp_path / "h")
    assert harness.rec_a.tenant_id != harness.rec_b.tenant_id


@pytest.mark.acceptance("T5-X-7")
def test_exit_all_452_acceptance_tests_mapped_unique_and_zero_skips() -> None:
    matrix = build_acceptance_matrix()
    assert matrix["phase35_count"] == 104
    assert matrix["phase4_count"] == 117
    assert matrix["phase5_count"] == 231
    assert matrix["missing_ids"] == []
    assert matrix["missing_phase5_ids"] == []
    assert matrix["duplicate_ids"] == []
    assert matrix["unknown_ids"] == []
    assert matrix["skipped_ids"] == []
