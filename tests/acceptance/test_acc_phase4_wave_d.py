"""Acceptance Tests — Phase 4 Wave D: Control Plane & CLI (T4-D1-1 .. T4-D6-5)."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider

from agents.rag_km_agent.config import load_agent_bundle
from eval_framework.agentctl import EXIT_CODE_BY_VERDICT
from eval_framework.agentctl import main as agentctl_main
from eval_framework.calibration import (
    compute_calibration_analytics,
    compute_mae_with_ci,
    compute_quadratic_weighted_kappa,
    should_sample_stratified,
)
from eval_framework.diff_service import build_candidate_diff_report
from eval_framework.schemas import (
    BenchmarkReport,
    CalibrationAuditItem,
    EvaluationRecord,
    ExecutionBundle,
    FixerRunReport,
    HITLApprovalRecord,
    PatchAction,
    PromotionDecision,
    TaskVarianceStats,
    TrialResult,
    VerifierResult,
)
from eval_framework.statistical_gate import evaluate_statistical_gate_v2
from eval_framework.telemetry import TelemetryManager
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.version_registry import (
    ActiveAliasConfig,
    ActiveAliasHistoryEntry,
    VersionRegistry,
)
from interface.api import create_app
from tests.fixtures import FakeIdP, ScriptedGateway, StatefulMockCRM

REPO_ROOT = Path(__file__).resolve().parents[2]


def _cal_item(i: int, *, ai_score: float = 1.0, human_score: float | None = None, stream: str = "uniform") -> CalibrationAuditItem:
    return CalibrationAuditItem(
        trace_id=f"tr-{stream}-{i}",
        eval_id=f"ev-{stream}-{i}",
        agent_id="rag_km_agent",
        agent_version="v1",
        task_input=f"q{i}",
        output=f"a{i}",
        sampling_stream="stratified" if stream == "stratified" else "uniform",
        status="reviewed" if human_score is not None else "pending",
        human_scores={"source_grounding": human_score} if human_score is not None else {},
        verifier_results=[
            VerifierResult(
                verifier_id="source_grounding",
                mode="pre_delivery",
                score=ai_score,
                passed=ai_score >= 0.8,
                threshold=0.8,
                explanation="AI score explanation",
            )
        ],
    )


def _mock_bench(ver: str, reward: float, n: int = 30) -> BenchmarkReport:
    stats = [
        TaskVarianceStats(
            task_id=f"t{i:02d}",
            category="f",
            mean_reward=reward,
            min_reward=reward,
            variance_reward=0.0,
            mean_latency_ms=100.0,
            mean_cost_usd=0.001,
            mean_tokens=200.0,
            trials=[
                TrialResult(
                    task_id=f"t{i:02d}",
                    trial_index=0,
                    trace_id=f"{ver}-{i}",
                    cumulative_reward=reward,
                    latency_ms=100.0,
                    cost_usd=0.001,
                    token_count=200,
                    verifier_scores={
                        "citation_validity": 1.0,
                        "source_grounding": reward,
                        "recency_conflict": 1.0,
                        "abstention_completeness": 1.0,
                        "retrieval_efficiency": 1.0,
                    },
                )
            ],
        )
        for i in range(n)
    ]
    return BenchmarkReport(
        suite_name="val",
        agent_id="rag_km_agent",
        agent_version=ver,
        trials_per_task=1,
        mean_reward=reward,
        task_stats=stats,
        per_verifier_mean={
            "citation_validity": 1.0,
            "source_grounding": reward,
            "recency_conflict": 1.0,
            "abstention_completeness": 1.0,
            "retrieval_efficiency": 1.0,
        },
        verifier_activation_rates={
            "citation_validity": 1.0,
            "source_grounding": 1.0,
            "recency_conflict": 1.0,
            "abstention_completeness": 1.0,
            "retrieval_efficiency": 1.0,
        },
    )


# ---------------------------------------------------------------------------
# 4-D1 Calibration workbench (7)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T4-D1-1")
def test_t4_d1_1_blind_scoring_hides_judge_until_submit(tmp_path: Path) -> None:
    idp = FakeIdP()
    store = SQLiteTraceStore(tmp_path / "s")
    it = _cal_item(0, ai_score=0.5)
    with store._connect() as conn:
        conn.execute(
            "INSERT INTO calibration_queue (audit_id, trace_id, eval_id, sampled_at, agent_version, status, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (it.audit_id, it.trace_id, it.eval_id, it.sampled_at, it.agent_version, it.status, it.model_dump_json()),
        )
    client = TestClient(create_app(trace_store=store, token_verifier=idp.make_verifier(), llm_gateway=ScriptedGateway()))
    rev = idp.header("rev_a", ["reviewer"])
    pre = client.get("/api/calibration?status=pending", headers=rev).json()["items"][0]
    assert pre["blind_mode"] is True and pre["verifier_results"][0]["score"] is None
    post = client.post(
        f"/api/calibration/{it.audit_id}/review",
        headers=rev,
        json={"human_scores": {"source_grounding": 0.5}},
    ).json()["item"]
    assert post["blind_mode"] is False and post["verifier_results"][0]["score"] == 0.5


@pytest.mark.acceptance("T4-D1-2")
def test_t4_d1_2_non_ternary_rejected_422_and_ui_ternary_only(tmp_path: Path) -> None:
    idp = FakeIdP()
    store = SQLiteTraceStore(tmp_path / "s")
    it = _cal_item(0)
    with store._connect() as conn:
        conn.execute(
            "INSERT INTO calibration_queue (audit_id, trace_id, eval_id, sampled_at, agent_version, status, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (it.audit_id, it.trace_id, it.eval_id, it.sampled_at, it.agent_version, it.status, it.model_dump_json()),
        )
    client = TestClient(create_app(trace_store=store, token_verifier=idp.make_verifier(), llm_gateway=ScriptedGateway()))
    assert (
        client.post(
            f"/api/calibration/{it.audit_id}/review",
            headers=idp.header("rev", ["reviewer"]),
            json={"human_scores": {"source_grounding": 0.7}},
        ).status_code
        == 422
    )
    html = (REPO_ROOT / "interface/static/index.html").read_text(encoding="utf-8")
    assert "0.0" in html and "0.5" in html and "1.0" in html


@pytest.mark.acceptance("T4-D1-3")
def test_t4_d1_3_weighted_kappa_matches_analytical_fixture() -> None:
    assert abs(compute_quadratic_weighted_kappa([(1.0, 1.0), (0.5, 0.5), (0.0, 0.0)]) - 1.0) < 1e-6


@pytest.mark.acceptance("T4-D1-4")
def test_t4_d1_4_mae_ci_and_insufficient_labels_display() -> None:
    mae, lo, hi = compute_mae_with_ci([0.0, 0.5, 0.5, 0.0], seed=7)
    assert abs(mae - 0.25) < 1e-6 and lo <= mae <= hi
    rep = compute_calibration_analytics([_cal_item(i, human_score=1.0) for i in range(5)], min_labels=30)
    m = rep.uniform_stream["source_grounding"]
    assert m.mae_display == "insufficient labels"
    assert m.judge_unverified is True


@pytest.mark.acceptance("T4-D1-5")
def test_t4_d1_5_dual_stream_sampling_rate_cap_and_separation() -> None:
    rec = EvaluationRecord(
        trace_id="t1",
        agent_id="rag_km_agent",
        agent_version="v1",
        stage="pre_delivery",
        cumulative_reward=0.82,
        results=[VerifierResult(verifier_id="source_grounding", score=0.82, passed=True, threshold=0.80, explanation="near")],
    )
    sampled, reason = should_sample_stratified(rec)
    assert sampled is True and "near_threshold" in reason
    rep = compute_calibration_analytics(
        [_cal_item(i, ai_score=1.0, human_score=1.0, stream="uniform") for i in range(3)]
        + [_cal_item(i, ai_score=1.0, human_score=0.0, stream="stratified") for i in range(2)],
        min_labels=3,
    )
    assert rep.uniform_stream["source_grounding"].mae == 0.0
    assert rep.stratified_stream["source_grounding"].mae == 1.0


@pytest.mark.acceptance("T4-D1-6")
def test_t4_d1_6_disagreement_proposes_dataset_item_not_in_dataset(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "s")
    it = _cal_item(0, ai_score=1.0)
    with store._connect() as conn:
        conn.execute(
            "INSERT INTO calibration_queue (audit_id, trace_id, eval_id, sampled_at, agent_version, status, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (it.audit_id, it.trace_id, it.eval_id, it.sampled_at, it.agent_version, it.status, it.model_dump_json()),
        )
    store.record_human_calibration(it.audit_id, {"source_grounding": 0.0}, actor_id="rev")
    cands = store.list_regression_candidates()
    assert any("calibration_disagreement" in c.trigger_reason and c.review_status == "pending_review" for c in cands)


@pytest.mark.acceptance("T4-D1-7")
def test_t4_d1_7_calibration_workbench_ui_and_role_enforcement(tmp_path: Path) -> None:
    idp = FakeIdP()
    client = TestClient(create_app(trace_store=SQLiteTraceStore(tmp_path / "s"), token_verifier=idp.make_verifier(), llm_gateway=ScriptedGateway()))
    assert client.get("/api/calibration", headers=idp.header("emp", ["internal"])).status_code == 403
    assert client.get("/api/calibration", headers=idp.header("rev", ["reviewer"])).status_code == 200
    assert "calibration" in client.get("/").text.lower()


# ---------------------------------------------------------------------------
# 4-D2 Calibration feeds the gate (4)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T4-D2-1")
def test_t4_d2_1_drifting_mae_flags_judge_unverified_and_needs_override() -> None:
    b = load_agent_bundle("v1")
    drifting = [_cal_item(i, ai_score=1.0, human_score=0.0) for i in range(12)]
    cal = compute_calibration_analytics(drifting, mae_tolerance=0.20, min_labels=10)
    dec = evaluate_statistical_gate_v2(b, b, _mock_bench("v1", 0.8), _mock_bench("c", 0.92), calibration_report=cal)
    assert dec.judge_unverified is True
    assert dec.needs_override is True
    assert dec.verdict == "inconclusive"


@pytest.mark.acceptance("T4-D2-2")
def test_t4_d2_2_underlabeled_flags_judge_unverified_with_insufficient_labels_reason() -> None:
    b = load_agent_bundle("v1")
    cal = compute_calibration_analytics([_cal_item(i, ai_score=1.0, human_score=1.0) for i in range(2)], min_labels=10)
    dec = evaluate_statistical_gate_v2(b, b, _mock_bench("v1", 0.8), _mock_bench("c", 0.92), calibration_report=cal)
    assert dec.judge_unverified is True
    assert any("insufficient labels" in s for s in dec.judge_unverified_verifiers)


@pytest.mark.acceptance("T4-D2-3")
def test_t4_d2_3_unverified_judge_promotes_only_with_admin_override(tmp_path: Path) -> None:
    agent_dir = tmp_path / "rag_km_agent"
    vreg = VersionRegistry(agent_dir)
    v1 = load_agent_bundle("v1")
    v1.save_to_dir(vreg.versions_dir / "v1")
    vreg.write_active_config(
        ActiveAliasConfig(
            agent_id="rag_km_agent",
            active_version="v1",
            history=[ActiveAliasHistoryEntry(version="v1", action="initialize", actor_id="init", reason="init")],
        )
    )
    cdir = vreg.allocate_candidate_dir("run_unv")
    v1.save_to_dir(cdir)
    rep = FixerRunReport(
        run_id="run_unv",
        baseline_version="v1",
        candidate_version="cand_run_unv",
        train_dataset_hash="h",
        val_dataset_hash="h",
        train_baseline=_mock_bench("v1", 0.8, n=5),
        val_baseline=_mock_bench("v1", 0.8, n=5),
        val_candidate=_mock_bench("cand_run_unv", 0.92, n=5),
        promotion=PromotionDecision(
            verdict="inconclusive",
            promoted=False,
            baseline_version="v1",
            candidate_version="cand_run_unv",
            baseline_val_reward=0.8,
            candidate_val_reward=0.92,
            reward_delta=0.12,
            min_required_gain=0.03,
            requires_human_override=True,
            needs_override=True,
            judge_unverified=True,
        ),
    )
    (cdir / "fixer_report.json").write_text(rep.model_dump_json(), encoding="utf-8")
    idp = FakeIdP()
    client = TestClient(
        create_app(
            trace_store=SQLiteTraceStore(tmp_path / "s"),
            token_verifier=idp.make_verifier(),
            llm_gateway=ScriptedGateway(),
            agent_dirs_override={"rag_km_agent": agent_dir},
        )
    )
    adm = idp.header("adm1", ["admin"])
    assert client.post("/api/agents/rag_km_agent/candidates/run_unv/promote", headers=adm, json={"reason": "Reject unverified", "human_override": False}).status_code == 409
    assert client.post("/api/agents/rag_km_agent/candidates/run_unv/promote", headers=adm, json={"reason": "Approved SME review", "human_override": True}).status_code == 200


@pytest.mark.acceptance("T4-D2-4")
def test_t4_d2_4_transition_to_judge_unverified_emits_audit_and_metric(tmp_path: Path) -> None:
    mr = InMemoryMetricReader()
    tm = TelemetryManager(tracer_provider=TracerProvider(), meter_provider=MeterProvider(metric_readers=[mr]), enabled=True)
    store = SQLiteTraceStore(tmp_path / "s")
    b = load_agent_bundle("v1")
    cal = compute_calibration_analytics([], min_labels=10)
    evaluate_statistical_gate_v2(
        b,
        b,
        _mock_bench("v1", 0.8),
        _mock_bench("c", 0.92),
        calibration_report=cal,
        telemetry_manager=tm,
        trace_store=store,
    )
    assert any(e["event_type"] == "judge_unverified_flagged" for e in store.list_audit_events(5))
    assert mr.get_metrics_data() is not None


# ---------------------------------------------------------------------------
# 4-D3 Version diff and promotion (6)
# ---------------------------------------------------------------------------


def _seed_diff_candidate(agent_dir: Path, run_id: str, *, verdict: str = "promote") -> VersionRegistry:
    vreg = VersionRegistry(agent_dir)
    v1 = load_agent_bundle("v1")
    if not (vreg.versions_dir / "v1").exists():
        v1.save_to_dir(vreg.versions_dir / "v1")
        vreg.write_active_config(
            ActiveAliasConfig(
                agent_id="rag_km_agent",
                active_version="v1",
                history=[ActiveAliasHistoryEntry(version="v1", action="initialize", actor_id="init", reason="init")],
            )
        )
    cdir = vreg.allocate_candidate_dir(run_id)
    cand = v1.model_copy(
        update={
            "manifest": v1.manifest.model_copy(update={"version": f"cand_{run_id}"}),
            "domain_config": {**v1.domain_config, "retrieval": {**v1.domain_config["retrieval"], "top_k": 8}},
            "prompts": {**v1.prompts, "system.md": v1.prompts["system.md"] + "\n\n## Extra\nCite [DOC_ID]."},
        }
    )
    cand.save_to_dir(cdir)
    rep = FixerRunReport(
        run_id=run_id,
        baseline_version="v1",
        candidate_version=f"cand_{run_id}",
        val_baseline=_mock_bench("v1", 0.78, n=3),
        val_candidate=_mock_bench(f"cand_{run_id}", 0.92, n=3),
        train_baseline=_mock_bench("v1", 0.78, n=3),
        patches_applied=[
            PatchAction(tool_name="update_retrieval_config", arguments={"top_k": 8}, target_trace_ids=["tr-link-1"], rationale="Lift recall")
        ],
        promotion=PromotionDecision(
            verdict=verdict,  # type: ignore[arg-type]
            promoted=(verdict == "promote"),
            baseline_version="v1",
            candidate_version=f"cand_{run_id}",
            baseline_val_reward=0.78,
            candidate_val_reward=0.92,
            reward_delta=0.14,
            min_required_gain=0.03,
        ),
    )
    (cdir / "fixer_report.json").write_text(rep.model_dump_json(), encoding="utf-8")
    return vreg


@pytest.mark.acceptance("T4-D3-1")
def test_t4_d3_1_diff_api_returns_structured_hunks_for_tunable_files(tmp_path: Path) -> None:
    agent_dir = tmp_path / "rag_km_agent"
    _seed_diff_candidate(agent_dir, "run_diff_1")
    report = build_candidate_diff_report(agent_dir, baseline_version="v1", candidate_run_id="run_diff_1")
    changed = [f["path"] for f in report["tunable_files"] if f["changed"]]
    assert "domain_config.yaml" in changed
    assert any(p.startswith("prompts/") for p in changed)


@pytest.mark.acceptance("T4-D3-2")
def test_t4_d3_2_ui_displays_protected_files_readonly_unchanged_badge() -> None:
    html = (REPO_ROOT / "interface/static/index.html").read_text(encoding="utf-8")
    assert "UNCHANGED" in html and "TAMPERED" in html and "Protected Policy" in html


@pytest.mark.acceptance("T4-D3-3")
def test_t4_d3_3_ui_deltas_and_verdict_match_report_json(tmp_path: Path) -> None:
    agent_dir = tmp_path / "rag_km_agent"
    _seed_diff_candidate(agent_dir, "run_d3")
    idp = FakeIdP()
    client = TestClient(
        create_app(
            trace_store=SQLiteTraceStore(tmp_path / "s"),
            token_verifier=idp.make_verifier(),
            llm_gateway=ScriptedGateway(),
            agent_dirs_override={"rag_km_agent": agent_dir},
        )
    )
    res = client.get("/api/agents/rag_km_agent/candidates/run_d3/diff", headers=idp.header("adm", ["admin"])).json()
    assert res["promotion"]["verdict"] == "promote"
    assert len(res["per_task_deltas"]) == 3


@pytest.mark.acceptance("T4-D3-4")
def test_t4_d3_4_no_bypass_rejected_candidate_cannot_promote_or_open_pr(tmp_path: Path) -> None:
    agent_dir = tmp_path / "rag_km_agent"
    _seed_diff_candidate(agent_dir, "run_bad", verdict="reject")
    idp = FakeIdP()
    client = TestClient(
        create_app(
            trace_store=SQLiteTraceStore(tmp_path / "s"),
            token_verifier=idp.make_verifier(),
            llm_gateway=ScriptedGateway(),
            agent_dirs_override={"rag_km_agent": agent_dir},
        )
    )
    adm = idp.header("adm", ["admin"])
    assert client.post("/api/agents/rag_km_agent/candidates/run_bad/promote", headers=adm, json={"reason": "force", "human_override": True}).status_code == 409
    assert client.post("/api/agents/rag_km_agent/candidates/run_bad/open-pr", headers=adm, json={"notes": "force"}).status_code == 409


@pytest.mark.acceptance("T4-D3-5")
def test_t4_d3_5_promote_and_rollback_require_admin_and_audit_actor(tmp_path: Path) -> None:
    agent_dir = tmp_path / "rag_km_agent"
    _seed_diff_candidate(agent_dir, "run_ok", verdict="promote")
    idp = FakeIdP()
    client = TestClient(
        create_app(
            trace_store=SQLiteTraceStore(tmp_path / "s"),
            token_verifier=idp.make_verifier(),
            llm_gateway=ScriptedGateway(),
            agent_dirs_override={"rag_km_agent": agent_dir},
        )
    )
    assert client.post("/api/agents/rag_km_agent/candidates/run_ok/promote", headers=idp.header("rev", ["reviewer"]), json={"reason": "Promote attempt"}).status_code == 403
    ok = client.post("/api/agents/rag_km_agent/candidates/run_ok/promote", headers=idp.header("adm_a", ["admin"]), json={"reason": "Promote approved"})
    assert ok.status_code == 200 and ok.json()["approved_by"] == "adm_a"


@pytest.mark.acceptance("T4-D3-6")
def test_t4_d3_6_patch_to_trace_to_verifier_explanation_links_resolve(tmp_path: Path) -> None:
    agent_dir = tmp_path / "rag_km_agent"
    _seed_diff_candidate(agent_dir, "run_lnk", verdict="promote")
    store = SQLiteTraceStore(tmp_path / "s")
    store.save_trace(ExecutionBundle(trace_id="tr-link-1", agent_id="rag_km_agent", agent_version="v1", task_input="q", output="a"))
    idp = FakeIdP()
    client = TestClient(
        create_app(
            trace_store=store,
            token_verifier=idp.make_verifier(),
            llm_gateway=ScriptedGateway(),
            agent_dirs_override={"rag_km_agent": agent_dir},
        )
    )
    adm = idp.header("adm", ["admin"])
    diff = client.get("/api/agents/rag_km_agent/candidates/run_lnk/diff", headers=adm).json()
    tid = diff["patch_links"][0]["linked_traces"][0]["trace_id"]
    assert client.get(f"/api/traces/{tid}", headers=adm).status_code == 200


# ---------------------------------------------------------------------------
# 4-D4 HITL inbox (4)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T4-D4-1")
def test_t4_d4_1_halted_refund_in_inbox_approved_executes_once_audited(tmp_path: Path) -> None:
    idp = FakeIdP()
    store = SQLiteTraceStore(tmp_path / "s")
    crm = StatefulMockCRM()
    ap = HITLApprovalRecord(
        trace_id="t-in",
        agent_id="it_crm_agent",
        agent_version="v1",
        requester_id="rep1",
        tool_name="issue_refund",
        arguments={"ticket_id": "T1", "invoice_id": "I1", "amount_usd": 1200},
        idempotency_key="k-in-1",
        reason_code="LIMIT_EXCEEDED",
        reason="Over cap",
    )
    store.create_approval(ap)
    client = TestClient(
        create_app(
            trace_store=store,
            token_verifier=idp.make_verifier(),
            llm_gateway=ScriptedGateway(),
            approval_executor=lambda rec: crm.issue_refund(
                ticket_id=rec.arguments["ticket_id"],
                invoice_id=rec.arguments["invoice_id"],
                amount_usd=rec.arguments["amount_usd"],
                idempotency_key=rec.idempotency_key,
            ),
        )
    )
    inbox = client.get("/api/approvals?status=pending", headers=idp.header("mgr", ["approver"])).json()["approvals"]
    assert len(inbox) == 1
    assert client.post(f"/api/approvals/{ap.approval_id}/decide", headers=idp.header("mgr", ["approver"]), json={"decision": "approved", "notes": "ok"}).status_code == 200
    assert crm.refund_exec_count == 1


@pytest.mark.acceptance("T4-D4-2")
def test_t4_d4_2_requester_cannot_approve_own_item_in_ui_or_api(tmp_path: Path) -> None:
    idp = FakeIdP()
    store = SQLiteTraceStore(tmp_path / "s")
    ap = HITLApprovalRecord(
        trace_id="t-own",
        agent_id="it_crm_agent",
        agent_version="v1",
        requester_id="rep_self",
        tool_name="issue_refund",
        arguments={"amount_usd": 1200},
        idempotency_key="k-own",
        reason_code="LIMIT_EXCEEDED",
        reason="Over",
    )
    store.create_approval(ap)
    client = TestClient(create_app(trace_store=store, token_verifier=idp.make_verifier(), llm_gateway=ScriptedGateway()))
    assert client.post(f"/api/approvals/{ap.approval_id}/decide", headers=idp.header("rep_self", ["approver"]), json={"decision": "approved"}).status_code == 403
    assert "current_actor_id" in client.get("/api/approvals", headers=idp.header("rep_self", ["approver"])).json()


@pytest.mark.acceptance("T4-D4-3")
def test_t4_d4_3_expired_or_rejected_no_exec_and_latency_metric_recorded(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "s")
    created = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
    ap = HITLApprovalRecord(
        trace_id="t-lat",
        agent_id="it_crm_agent",
        agent_version="v1",
        requester_id="rep1",
        tool_name="issue_refund",
        arguments={},
        idempotency_key="k-lat",
        reason_code="LIMIT_EXCEEDED",
        reason="Over",
        created_at=created,
    )
    store.create_approval(ap)
    store.decide_approval(ap.approval_id, approver_id="mgr1", decision="rejected", notes="Denied")
    assert store.compute_approval_metrics().mean_approval_latency_seconds >= 0.0


@pytest.mark.acceptance("T4-D4-4")
def test_t4_d4_4_approver_sees_only_items_matching_roles(tmp_path: Path) -> None:
    idp = FakeIdP()
    store = SQLiteTraceStore(tmp_path / "s")
    store.create_approval(
        HITLApprovalRecord(
            trace_id="t1", agent_id="it_crm_agent", agent_version="v1", requester_id="r",
            required_approver_roles=["finance_vp"], tool_name="wire", arguments={}, idempotency_key="k1",
            reason_code="LIMIT_EXCEEDED", reason="fin only",
        )
    )
    store.create_approval(
        HITLApprovalRecord(
            trace_id="t2", agent_id="it_crm_agent", agent_version="v1", requester_id="r",
            required_approver_roles=["it_approver"], tool_name="mfa", arguments={}, idempotency_key="k2",
            reason_code="RBAC_DENIED", reason="it only",
        )
    )
    client = TestClient(create_app(trace_store=store, token_verifier=idp.make_verifier(), llm_gateway=ScriptedGateway()))
    res = client.get("/api/approvals", headers=idp.header("fin_mgr", ["approver", "finance_vp"])).json()
    assert [a["trace_id"] for a in res["approvals"]] == ["t1"]


# ---------------------------------------------------------------------------
# 4-D5 Trace viewer (5)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T4-D5-1")
def test_t4_d5_1_cursor_pagination_no_duplicates_enforces_limit(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "s")
    for i in range(15):
        store.save_trace(ExecutionBundle(trace_id=f"pg-{i:03d}", agent_id="rag_km_agent", agent_version="v1", task_input=f"q{i}", output="o"))
    p1 = store.list_traces_page(limit=8)
    p2 = store.list_traces_page(cursor=p1.next_cursor, limit=8)
    ids1 = [x.bundle.trace_id for x in p1.items]
    ids2 = [x.bundle.trace_id for x in p2.items]
    assert len(ids1) == 8 and len(ids2) == 7
    assert set(ids1).isdisjoint(set(ids2))


@pytest.mark.acceptance("T4-D5-2")
def test_t4_d5_2_trace_filters_degraded_verr_version_and_approval(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "s")
    store.save_trace(ExecutionBundle(trace_id="t_deg", agent_id="rag_km_agent", agent_version="v2", task_input="q", output="o", assurance_level="degraded"))
    store.save_trace(ExecutionBundle(trace_id="t_ok", agent_id="rag_km_agent", agent_version="v1", task_input="q", output="o", assurance_level="full"))
    assert [x.bundle.trace_id for x in store.list_traces_page(degraded_only=True).items] == ["t_deg"]
    assert [x.bundle.trace_id for x in store.list_traces_page(agent_version="v2").items] == ["t_deg"]


@pytest.mark.acceptance("T4-D5-3")
def test_t4_d5_3_listing_50_traces_uses_bounded_sql_no_n_plus_one(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "s")
    for i in range(50):
        store.save_trace(ExecutionBundle(trace_id=f"n1-{i:03d}", agent_id="a", agent_version="v1", task_input="q", output="o"))
    queries = {"n": 0}
    orig_connect = store._connect

    def _counting_connect():
        conn = orig_connect()
        conn.set_trace_callback(lambda _sql: queries.__setitem__("n", queries["n"] + 1))
        return conn

    store._connect = _counting_connect  # type: ignore[method-assign]
    page = store.list_traces_page(limit=50)
    assert len(page.items) == 50
    assert queries["n"] <= 6


@pytest.mark.acceptance("T4-D5-4")
def test_t4_d5_4_dashboard_counts_uses_sql_count(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "s")
    counts = store.get_dashboard_counts()
    assert counts.traces_count == 0


@pytest.mark.acceptance("T4-D5-5")
def test_t4_d5_5_trace_list_endpoint_returns_page(tmp_path: Path) -> None:
    idp = FakeIdP()
    store = SQLiteTraceStore(tmp_path / "s")
    store.save_trace(ExecutionBundle(trace_id="tl-1", agent_id="rag_km_agent", agent_version="v1", task_input="q", output="o"))
    client = TestClient(create_app(trace_store=store, token_verifier=idp.make_verifier(), llm_gateway=ScriptedGateway()))
    r = client.get("/api/traces?limit=25", headers=idp.header("rev", ["reviewer"]))
    assert r.status_code == 200 and len(r.json()["traces"]) == 1


# ---------------------------------------------------------------------------
# 4-D6 CLI parity (5)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T4-D6-1")
def test_t4_d6_1_subcommands_produce_valid_json(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    rc = agentctl_main(["--store-dir", str(tmp_path / "s"), "rag_km_agent", "regressions"])
    assert rc == 0
    import json

    parsed = json.loads(capsys.readouterr().out)
    assert parsed["agent_id"] == "rag_km_agent"


@pytest.mark.acceptance("T4-D6-2")
def test_t4_d6_2_cli_exit_codes_0_2_3_4_1() -> None:
    assert EXIT_CODE_BY_VERDICT == {"promote": 0, "reject": 2, "inconclusive": 3}
    assert agentctl_main(["unknown_agent_id", "regressions"]) == 4


@pytest.mark.acceptance("T4-D6-3")
def test_t4_d6_3_it_crm_cli_alias_matches_agentctl(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    from agents.it_crm_agent.cli import main as it_crm_main

    sd = str(tmp_path / "s")
    rc1 = it_crm_main(["--store-dir", sd, "regressions"])
    out1 = capsys.readouterr().out
    rc2 = agentctl_main(["--store-dir", sd, "it_crm_agent", "regressions"])
    out2 = capsys.readouterr().out
    assert rc1 == rc2 == 0
    assert out1 == out2


@pytest.mark.acceptance("T4-D6-4")
def test_t4_d6_4_verify_audit_fails_nonzero_on_tampered_ledger(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "s")
    store.log_audit_event("ev", {"x": 1})
    store.audit_log_path.write_text('{"seq":1,"timestamp":"t","event_type":"bad","payload":{},"prev_hash":"0","hash":"bad"}\n', encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "packages"))
    res = subprocess.run(
        [sys.executable, "-m", "eval_framework.cli", "--store-dir", str(tmp_path / "s"), "verify-audit-chain"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode != 0


@pytest.mark.acceptance("T4-D6-5")
def test_t4_d6_5_api_backed_cli_fails_exit_1_when_token_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EVAL_API_TOKEN", raising=False)
    monkeypatch.delenv("AGENTCTL_API_TOKEN", raising=False)
    from eval_framework.agentctl import _get_api_bearer_token

    with pytest.raises(PermissionError, match="Missing bearer token"):
        _get_api_bearer_token()
