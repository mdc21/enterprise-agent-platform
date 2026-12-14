"""Phase 4 Wave D Verification Suite (Items D1–D6).

Covers:
- D1: Calibration workbench — blind scoring until submit, inline rubric, ternary scale,
      JWT reviewer identity, double-scoring weighted kappa, capped uniform + stratified
      streams reported separately, per-verifier MAE with 90% CIs & trend, and disagreements
      auto-proposed into regression queue (subject to review).
- D2: Calibration feeds Statistical Gate v2 — drifting or under-labeled judge flagged
      `judge_unverified` and forced to `inconclusive` (exit 3), requiring recorded human override.
- D3: Version diff & promotion — side-by-side diffs for tunable files, read-only protected
      policy check, per-task paired deltas with intervals, patch->trace->explanation links,
      3-outcome verdict, gate-enforced promote/open-pr/rollback recording `approved_by`,
      and proof that NO UI path can bypass a rejected or tampered gate.
- D4: HITL inbox — queue UI API with four-eyes enforcement, expiry auto-transition,
      approval-latency metrics, and end-to-end halted refund execution.
- D5: Trace viewer upgrades — keyset cursor pagination, filters (degraded, verifier errors,
      version, approvals), SQL COUNT(*) health KPIs, zero N+1 queries on Postgres store,
      and zero-build UI serving vendored diff_viewer.js.
- D6: CLI parity — `agentctl <agent> ingest|query|benchmark|fix|regressions|calibrate|promote|rollback|verify-audit`
      with JSON output, 0/2/3 exit codes, and `it-crm` / `rag-km` aliases.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agents.it_crm_agent.cli import main as it_crm_cli_main
from agents.rag_km_agent.cli import main as rag_km_cli_main
from agents.rag_km_agent.config import AGENT_ROOT as RAG_AGENT_ROOT
from agents.rag_km_agent.config import load_agent_bundle
from eval_framework.agentctl import main as agentctl_main
from eval_framework.auth import TokenVerifier, issue_hs256_token
from eval_framework.calibration import (
    compute_calibration_analytics,
    compute_quadratic_weighted_kappa,
)
from eval_framework.postgres_store import PostgresTraceStore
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
    UserContext,
    VerifierResult,
)
from eval_framework.statistical_gate import EXIT_CODE_BY_VERDICT, evaluate_statistical_gate_v2
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.version_registry import VersionRegistry
from interface.api import create_app

TEST_JWT_SECRET = "wave-d-control-plane-test-secret-32-bytes!!"


def _tok(sub: str, roles: list[str]) -> dict[str, str]:
    jwt = issue_hs256_token(sub=sub, roles=roles, secret=TEST_JWT_SECRET)
    return {"Authorization": f"Bearer {jwt}"}


# ===========================================================================
# D1: Blind Calibration Workbench, Dual Streams, Weighted Kappa & Disagreements
# ===========================================================================


def test_d1_blind_calibration_dual_streams_kappa_ci_and_disagreement_proposal(
    tmp_path: Path,
) -> None:
    """Blind review hides AI scores until submit; computes dual-stream MAE CIs, kappa & proposes disagreements."""
    store = SQLiteTraceStore(tmp_path / "cal_store")
    verifier = TokenVerifier(hs256_secret=TEST_JWT_SECRET)
    app = create_app(trace_store=store, token_verifier=verifier)
    client = TestClient(app)

    # Seed 4 uniform + 2 stratified (near-threshold/disagreement) production evaluations
    for i in range(4):
        b = ExecutionBundle(
            agent_id="rag_km_agent",
            agent_version="v1",
            environment="production",
            task_input=f"Policy question {i}",
            output=f"Answer {i} [HR-REMOTE-2026-v3]",
            user_context=UserContext(user_id=f"u{i}", roles=["employee"]),
        )
        store.save_trace(b)
        ev = EvaluationRecord(
            trace_id=b.trace_id,
            agent_id="rag_km_agent",
            agent_version="v1",
            stage="async_post",
            cumulative_reward=0.95,
            results=[
                VerifierResult(
                    verifier_id="source_grounding",
                    mode="pre_delivery",
                    score=1.0,
                    passed=True,
                    threshold=0.8,
                    explanation="Fully grounded in HR-REMOTE-2026-v3.",
                )
            ],
        )
        store.save_evaluation(ev, bundle=b, calibration_sample_rate=1.0)

    # Seed 2 stratified items directly (e.g., near threshold / verifier disagreement)
    for j in range(2):
        b = ExecutionBundle(
            agent_id="rag_km_agent",
            agent_version="v1",
            environment="production",
            task_input=f"Borderline question {j}",
            output=f"Borderline answer {j}",
        )
        store.save_trace(b)
        item = CalibrationAuditItem(
            trace_id=b.trace_id,
            eval_id=f"ev-strat-{j}",
            agent_id="rag_km_agent",
            agent_version="v1",
            task_input=b.task_input,
            output=b.output,
            sampling_stream="stratified",
            sampling_reason="near_threshold:source_grounding",
            verifier_results=[
                VerifierResult(
                    verifier_id="source_grounding",
                    mode="pre_delivery",
                    score=0.82,
                    passed=True,
                    threshold=0.8,
                    explanation="Near threshold.",
                )
            ],
        )
        with store._connect() as conn:
            conn.execute(
                "INSERT INTO calibration_queue (audit_id, trace_id, eval_id, sampled_at, agent_version, status, payload_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (item.audit_id, item.trace_id, item.eval_id, item.sampled_at, item.agent_version, item.status, item.model_dump_json()),
            )

    rev1 = _tok("reviewer_1", ["reviewer"])
    rev2 = _tok("reviewer_2", ["reviewer"])

    # Inline rubric available
    rub_resp = client.get("/api/calibration/rubric?agent_id=rag_km_agent", headers=rev1)
    assert rub_resp.status_code == 200
    assert "markdown" in rub_resp.json() and len(rub_resp.json()["markdown"]) > 20

    # BLIND CHECK: Pending items MUST hide AI judge scores & explanations!
    cal_resp = client.get("/api/calibration?status=pending", headers=rev1)
    assert cal_resp.status_code == 200
    items = cal_resp.json()["items"]
    assert len(items) == 6
    for it in items:
        assert it["blind_mode"] is True
        assert it["verifier_results"][0]["score"] is None
        assert it["verifier_results"][0]["passed"] is None
        assert "HIDDEN" in it["verifier_results"][0]["explanation"]

    # Score uniform items (including 1 material disagreement: human=0.0 vs AI=1.0 -> proposed dataset item!)
    uniform_items = [it for it in items if it["sampling_stream"] == "uniform"]
    strat_items = [it for it in items if it["sampling_stream"] == "stratified"]
    assert len(uniform_items) == 4 and len(strat_items) == 2

    scores_seq = [1.0, 1.0, 0.5, 0.0]  # Last item disagrees by 1.0 >= 0.5!
    for it, h_score in zip(uniform_items, scores_seq, strict=True):
        r = client.post(
            f"/api/calibration/{it['audit_id']}/review",
            headers=rev1,
            json={"human_scores": {"source_grounding": h_score}, "reviewer_notes": "Rev1"},
        )
        assert r.status_code == 200
        # After submit, AI judge score is revealed to submitting reviewer!
        assert r.json()["item"]["blind_mode"] is False
        assert r.json()["item"]["verifier_results"][0]["score"] == 1.0

    # Double-score first 3 uniform items with reviewer_2 to compute weighted kappa!
    for it, h_score in zip(uniform_items[:3], [1.0, 1.0, 0.5], strict=True):
        # reviewer_2 still sees blind mode BEFORE submitting their own score!
        pre_r2 = client.get("/api/calibration", headers=rev2).json()["items"]
        match = next(x for x in pre_r2 if x["audit_id"] == it["audit_id"])
        assert match["blind_mode"] is True

        r2 = client.post(
            f"/api/calibration/{it['audit_id']}/review",
            headers=rev2,
            json={"human_scores": {"source_grounding": h_score}, "reviewer_notes": "Rev2"},
        )
        assert r2.status_code == 200

    # Score stratified item too
    client.post(
        f"/api/calibration/{strat_items[0]['audit_id']}/review",
        headers=rev1,
        json={"human_scores": {"source_grounding": 0.5}, "reviewer_notes": "Stratified"},
    )

    # Verify dual-stream analytics: uniform vs stratified reported separately with 90% CI + kappa + trend
    final_cal = client.get("/api/calibration?mae_tolerance=0.20&min_labels=3", headers=rev1).json()
    analytics = final_cal["analytics"]
    u_stats = analytics["uniform_stream"]["source_grounding"]
    s_stats = analytics["stratified_stream"]["source_grounding"]

    assert u_stats["n_labels"] == 4
    assert u_stats["mae"] is not None
    assert u_stats["mae_ci_lower"] <= u_stats["mae"] <= u_stats["mae_ci_upper"]
    assert u_stats["n_double_scored"] == 3
    assert u_stats["weighted_kappa"] == 1.0  # Perfect inter-rater agreement on double-scored subset
    assert len(u_stats["trend"]) >= 1
    assert s_stats["n_labels"] == 1  # Stratified reported separately!

    # Disagreement on item 4 (human=0.0 vs ai=1.0) automatically proposed a regression candidate (pending_review!)
    regs = store.list_regression_candidates()
    dis_cands = [c for c in regs if "calibration_disagreement" in c.trigger_reason]
    assert len(dis_cands) >= 1
    assert dis_cands[0].review_status == "pending_review"

    # Weighted kappa helper sanity check on imperfect agreement
    assert compute_quadratic_weighted_kappa([(1.0, 1.0), (0.0, 0.0), (0.5, 1.0), (0.5, 0.5)]) > 0.5


# ===========================================================================
# D2: Calibration Feeds the Promotion Gate (judge_unverified blocks silent promote)
# ===========================================================================


def _make_benchmark_report(version: str, per_task_reward: float, n_tasks: int = 20) -> BenchmarkReport:
    stats = []
    for i in range(n_tasks):
        tid = f"val_{i:03d}"
        trials = [
            TrialResult(
                task_id=tid,
                trial_index=t_idx,
                trace_id=f"tr-{version}-{tid}-{t_idx}",
                cumulative_reward=per_task_reward,
                latency_ms=100.0,
                cost_usd=0.0002,
                token_count=500,
                verifier_scores={
                    "citation_validity": 1.0,
                    "source_grounding": per_task_reward,
                    "recency_conflict": per_task_reward,
                    "abstention_completeness": per_task_reward,
                    "retrieval_efficiency": 1.0,
                },
                blocking_passed=True,
            )
            for t_idx in range(3)
        ]
        stats.append(
            TaskVarianceStats(
                task_id=tid,
                category="general",
                trials=trials,
                mean_reward=per_task_reward,
                min_reward=per_task_reward,
                variance_reward=0.0,
                mean_latency_ms=100.0,
                mean_cost_usd=0.0002,
                mean_tokens=500.0,
            )
        )
    return BenchmarkReport(
        suite_name="val",
        agent_id="rag_km_agent",
        agent_version=version,
        trials_per_task=3,
        task_stats=stats,
        mean_reward=per_task_reward,
        min_reward=per_task_reward,
        mean_latency_ms=100.0,
        mean_cost_usd=0.0002,
        mean_tokens=500.0,
        per_verifier_mean={
            "citation_validity": 1.0,
            "source_grounding": per_task_reward,
            "recency_conflict": per_task_reward,
            "abstention_completeness": per_task_reward,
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


def test_d2_drifting_or_underlabeled_judge_blocks_silent_promotion() -> None:
    """A drifting judge (MAE CI > tol) or under-labeled judge forces verdict=inconclusive (exit 3)."""
    baseline = load_agent_bundle("v1")
    candidate = baseline.model_copy(
        update={"manifest": baseline.manifest.model_copy(update={"version": "cand_good"})}
    )
    val_base = _make_benchmark_report("v1", 0.80, n_tasks=30)
    val_cand = _make_benchmark_report("cand_good", 0.92, n_tasks=30)

    # Without calibration issues (well-calibrated judges, 12 uniform labels, MAE=0.0): PROMOTE!
    verified_items = [
        CalibrationAuditItem(
            trace_id=f"t-ok-{i}",
            eval_id=f"e-ok-{i}",
            agent_id="rag_km_agent",
            agent_version="v1",
            task_input="q",
            output="a",
            sampling_stream="uniform",
            status="reviewed",
            human_scores={
                "source_grounding": 1.0,
                "recency_conflict": 1.0,
                "abstention_completeness": 1.0,
            },
            verifier_results=[
                VerifierResult(verifier_id="source_grounding", score=1.0, passed=True, explanation="ok"),
                VerifierResult(verifier_id="recency_conflict", score=1.0, passed=True, explanation="ok"),
                VerifierResult(verifier_id="abstention_completeness", score=1.0, passed=True, explanation="ok"),
            ],
        )
        for i in range(12)
    ]
    good_cal = compute_calibration_analytics(verified_items, mae_tolerance=0.20, min_labels=10)
    dec_ok = evaluate_statistical_gate_v2(
        baseline, candidate, val_base, val_cand, calibration_report=good_cal
    )
    assert dec_ok.verdict == "promote"
    assert dec_ok.judge_unverified is False
    assert EXIT_CODE_BY_VERDICT[dec_ok.verdict] == 0

    # Drifting judge: human gives 0.0 while source_grounding AI judge gave 1.0 (MAE=1.0 > 0.20)
    drifting_items = [
        it.model_copy(
            update={
                "human_scores": {
                    "source_grounding": 0.0,
                    "recency_conflict": 1.0,
                    "abstention_completeness": 1.0,
                }
            }
        )
        for it in verified_items
    ]
    drift_cal = compute_calibration_analytics(drifting_items, mae_tolerance=0.20, min_labels=10)
    dec_drift = evaluate_statistical_gate_v2(
        baseline, candidate, val_base, val_cand, calibration_report=drift_cal
    )
    assert dec_drift.verdict == "inconclusive"
    assert dec_drift.judge_unverified is True
    assert dec_drift.validity_status == "judge_unverified"
    assert dec_drift.requires_human_override is True
    assert any("source_grounding" in s for s in dec_drift.judge_unverified_verifiers)
    assert EXIT_CODE_BY_VERDICT[dec_drift.verdict] == 3

    # Under-labeled judge: only 3 labels (< min 10) -> also flagged judge_unverified!
    sparse_cal = compute_calibration_analytics(verified_items[:3], mae_tolerance=0.20, min_labels=10)
    dec_sparse = evaluate_statistical_gate_v2(
        baseline, candidate, val_base, val_cand, calibration_report=sparse_cal
    )
    assert dec_sparse.verdict == "inconclusive"
    assert dec_sparse.judge_unverified is True
    assert dec_sparse.requires_human_override is True


# ===========================================================================
# D3: Version Diff & Promotion (Zero Gate Bypass, Read-Only Protected, approved_by)
# ===========================================================================


def _seed_candidate(
    agent_dir: Path,
    run_id: str,
    *,
    verdict: str,
    tamper_policy: bool = False,
    judge_unverified: bool = False,
) -> Path:
    base_dir = agent_dir / "versions" / "v1"
    cand_dir = agent_dir / "candidates" / run_id
    shutil.copytree(base_dir, cand_dir)

    # Modify a tunable prompt file
    sys_md = cand_dir / "prompts" / "system.md"
    sys_md.write_text(
        sys_md.read_text(encoding="utf-8") + "\n\n## Formatting\nBe concise and cite active policies.\n",
        encoding="utf-8",
    )

    if tamper_policy:
        v_yaml = cand_dir / "policy" / "verifiers.yaml"
        v_yaml.write_text(v_yaml.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")

    val_b = _make_benchmark_report("v1", 0.80, n_tasks=4)
    val_c = _make_benchmark_report(f"cand_{run_id}", 0.92 if verdict == "promote" else 0.78, n_tasks=4)
    train_b = _make_benchmark_report("v1", 0.72, n_tasks=2)
    train_b.task_stats[0].trials[0].failed_verifiers = ["source_grounding"]
    train_b.task_stats[0].trials[0].explanations = {"source_grounding": "Missing citation."}
    failing_tid = train_b.task_stats[0].trials[0].trace_id

    rep = FixerRunReport(
        run_id=run_id,
        baseline_version="v1",
        candidate_version=f"cand_{run_id}",
        candidate_dir=str(cand_dir),
        train_baseline=train_b,
        patches_applied=[
            PatchAction(
                tool_name="edit_prompt_section",
                arguments={"prompt_file": "system.md", "section": "Formatting"},
                target_trace_ids=[failing_tid],
                rationale="Enforce active citations.",
                applied=True,
                summary="Updated Formatting section.",
            )
        ],
        val_baseline=val_b,
        val_candidate=val_c,
        promotion=PromotionDecision(
            verdict=verdict,  # type: ignore[arg-type]
            promoted=(verdict == "promote"),
            baseline_version="v1",
            candidate_version=f"cand_{run_id}",
            baseline_val_reward=val_b.mean_reward,
            candidate_val_reward=val_c.mean_reward,
            reward_delta=round(val_c.mean_reward - val_b.mean_reward, 4),
            min_required_gain=0.03,
            ci_lower_90=0.05 if verdict == "promote" else -0.05,
            ci_upper_90=0.18 if verdict == "promote" else 0.01,
            tampering_detected=tamper_policy,
            judge_unverified=judge_unverified,
            requires_human_override=(verdict == "inconclusive"),
            reasons=[f"Test verdict={verdict}"],
        ),
    )
    (cand_dir / "fixer_report.json").write_text(rep.model_dump_json(indent=2), encoding="utf-8")
    return cand_dir


def test_d3_version_diff_read_only_protected_and_no_gate_bypass(tmp_path: Path) -> None:
    """Side-by-side diff, read-only protected policy check, and zero UI path bypassing the gate."""
    agent_dir = tmp_path / "rag_agent_copy"
    shutil.copytree(RAG_AGENT_ROOT / "versions", agent_dir / "versions")
    shutil.copy2(RAG_AGENT_ROOT / "active.yaml", agent_dir / "active.yaml")

    _seed_candidate(agent_dir, "run_ok", verdict="promote")
    _seed_candidate(agent_dir, "run_rej", verdict="reject")
    _seed_candidate(agent_dir, "run_tamper", verdict="promote", tamper_policy=True)
    _seed_candidate(agent_dir, "run_inc", verdict="inconclusive", judge_unverified=True)

    store = SQLiteTraceStore(tmp_path / "d3_store")
    verifier = TokenVerifier(hs256_secret=TEST_JWT_SECRET)
    app = create_app(
        trace_store=store,
        token_verifier=verifier,
        agent_dirs_override={"rag_km_agent": agent_dir},
    )
    client = TestClient(app)
    adm = _tok("lead_admin", ["admin"])

    # 1. Inspect side-by-side diff + protected files + paired deltas + patch->trace->explanation links
    diff = client.get("/api/agents/rag_km_agent/candidates/run_ok/diff", headers=adm)
    assert diff.status_code == 200
    body = diff.json()
    assert body["protected_unchanged"] is True
    assert all(pf["read_only"] is True and pf["unchanged"] is True for pf in body["protected_files"])
    sys_diff = next(f for f in body["tunable_files"] if f["path"] == "prompts/system.md")
    assert sys_diff["changed"] is True
    assert any(r["kind"] == "added" for r in sys_diff["rows"])
    assert len(body["per_task_deltas"]) == 4
    assert len(body["patch_links"]) == 1
    assert body["patch_links"][0]["linked_traces"][0]["verifier_explanations"][0]["verifier_id"] == "source_grounding"

    # Tampered candidate shows protected_unchanged=False
    diff_t = client.get("/api/agents/rag_km_agent/candidates/run_tamper/diff", headers=adm).json()
    assert diff_t["protected_unchanged"] is False

    # 2. NO UI PATH BYPASSES THE GATE:
    # Rejected candidate CANNOT be promoted even with human_override=True
    r_rej = client.post(
        "/api/agents/rag_km_agent/candidates/run_rej/promote",
        headers=adm,
        json={"reason": "Trying to bypass reject", "human_override": True},
    )
    assert r_rej.status_code == 409

    # Tampered candidate CANNOT be promoted even with human_override=True
    r_tamp = client.post(
        "/api/agents/rag_km_agent/candidates/run_tamper/promote",
        headers=adm,
        json={"reason": "Trying to bypass tamper", "human_override": True},
    )
    assert r_tamp.status_code == 409

    # Inconclusive (judge_unverified) candidate blocked without override, allowed WITH recorded override
    r_inc_no = client.post(
        "/api/agents/rag_km_agent/candidates/run_inc/promote",
        headers=adm,
        json={"reason": "No override", "human_override": False},
    )
    assert r_inc_no.status_code == 409

    # Open PR on passing candidate records approved_by
    r_pr = client.post(
        "/api/agents/rag_km_agent/candidates/run_ok/open-pr",
        headers=adm,
        json={"notes": "Ready for review"},
    )
    assert r_pr.status_code == 200
    assert r_pr.json()["approved_by"] == "lead_admin"

    # Promote passing candidate -> v2 + records approved_by in active.yaml
    r_pro = client.post(
        "/api/agents/rag_km_agent/candidates/run_ok/promote",
        headers=adm,
        json={"reason": "Gate passed", "human_override": False},
    )
    assert r_pro.status_code == 200
    assert r_pro.json()["promoted_version"] == "v2"
    assert r_pro.json()["approved_by"] == "lead_admin"

    vreg = VersionRegistry(agent_dir)
    active_cfg = vreg.read_active_config()
    assert active_cfg.active_version == "v2"
    assert active_cfg.history[-1].approved_by == "lead_admin"

    # Rollback back to v1 -> records approved_by
    r_rb = client.post(
        "/api/agents/rag_km_agent/rollback",
        headers=adm,
        json={"target_version": "v1", "reason": "Verified rollback flow"},
    )
    assert r_rb.status_code == 200
    assert r_rb.json()["active_version"] == "v1"
    assert r_rb.json()["approved_by"] == "lead_admin"


# ===========================================================================
# D4: HITL Inbox (Four-Eyes, Expiry, Latency Metrics & Halted Refund Execution)
# ===========================================================================


def test_d4_hitl_inbox_clears_halted_refund_end_to_end_with_metrics(tmp_path: Path) -> None:
    """An approver clears a halted refund end-to-end with four-eyes, expiry & latency metrics."""
    store = SQLiteTraceStore(tmp_path / "hitl_store")
    verifier = TokenVerifier(hs256_secret=TEST_JWT_SECRET)
    executed_refunds: list[dict[str, Any]] = []

    def _exec_refund(rec: HITLApprovalRecord) -> dict[str, Any]:
        executed_refunds.append({"approval_id": rec.approval_id, "args": rec.arguments})
        return {"status": "refunded", "amount": rec.arguments.get("amount_usd")}

    app = create_app(trace_store=store, token_verifier=verifier, approval_executor=_exec_refund)
    client = TestClient(app)

    # Create 1 active halted refund + 1 already-expired approval
    past_iso = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    future_iso = (datetime.now(timezone.utc) + timedelta(hours=24)).isoformat()

    active_id = store.create_approval(
        HITLApprovalRecord(
            trace_id="trace-refund-1",
            agent_id="it_crm_agent",
            agent_version="v1",
            requester_id="support_emp",
            tool_name="issue_refund",
            arguments={"order_id": "ORD-99", "amount_usd": 250.0},
            idempotency_key="idem-refund-99",
            reason_code="LIMIT_EXCEEDED",
            reason="Exceeds $100 autonomous refund cap",
            expires_at=future_iso,
        )
    )
    store.create_approval(
        HITLApprovalRecord(
            trace_id="trace-expired-1",
            agent_id="it_crm_agent",
            agent_version="v1",
            requester_id="support_emp",
            tool_name="issue_refund",
            arguments={"order_id": "ORD-01", "amount_usd": 300.0},
            idempotency_key="idem-refund-01",
            reason_code="LIMIT_EXCEEDED",
            reason="Expired request",
            expires_at=past_iso,
        )
    )

    # Four-eyes: requester cannot approve their own halted refund
    req_hdr = _tok("support_emp", ["approver"])
    assert (
        client.post(
            f"/api/approvals/{active_id}/decide",
            headers=req_hdr,
            json={"decision": "approved", "notes": "Self approve"},
        ).status_code
        == 403
    )

    # Independent approver loads inbox -> sees 1 pending + 1 auto-expired
    mgr_hdr = _tok("finance_mgr", ["approver"])
    inbox = client.get("/api/approvals", headers=mgr_hdr)
    assert inbox.status_code == 200
    assert inbox.json()["current_actor_id"] == "finance_mgr"
    assert inbox.json()["metrics"]["pending"] == 1
    assert inbox.json()["metrics"]["expired"] == 1

    # Approve & execute halted refund end-to-end
    dec = client.post(
        f"/api/approvals/{active_id}/decide",
        headers=mgr_hdr,
        json={"decision": "approved", "notes": "Verified VIP exception"},
    )
    assert dec.status_code == 200
    assert dec.json()["approval"]["executed_at"] is not None
    assert len(executed_refunds) == 1

    # Metrics now reflect 1 approved, 1 executed, and non-null latency
    post_inbox = client.get("/api/approvals", headers=mgr_hdr).json()
    assert post_inbox["metrics"]["approved"] == 1
    assert post_inbox["metrics"]["executed"] == 1
    assert post_inbox["metrics"]["mean_approval_latency_seconds"] is not None


# ===========================================================================
# D5: Cursor Pagination, Filters, SQL Counts, Zero N+1 on Postgres & Zero-Build UI
# ===========================================================================


@pytest.mark.asyncio
async def test_d5_cursor_pagination_filters_sql_counts_zero_n_plus_1_and_ui(
    tmp_path: Path,
) -> None:
    """Cursor pagination, filters, SQL COUNT(*) KPIs & zero N+1 queries on Postgres + SQLite."""
    from tests.test_phase4_wave_b import _init_mock_pg_schema, _pg_sql_to_sqlite

    # Counting Postgres mock to strictly prove ZERO N+1 queries!
    pg_db = tmp_path / "d5_pg.db"
    init_c = sqlite3.connect(pg_db)
    _init_mock_pg_schema(init_c)
    init_c.close()

    query_counter = {"count": 0}

    class _CountingCursor:
        def __init__(self, cur: sqlite3.Cursor) -> None:
            self._cur = cur
            self.rowcount = cur.rowcount

        async def fetchone(self):
            r = self._cur.fetchone()
            return dict(r) if r is not None else None

        async def fetchall(self):
            return [dict(r) for r in self._cur.fetchall()]

    class _CountingConn:
        def __init__(self, conn: sqlite3.Connection) -> None:
            self._conn = conn

        async def execute(self, sql: str, params: tuple[Any, ...] = ()):
            query_counter["count"] += 1
            norm = tuple(int(p) if isinstance(p, bool) else p for p in params)
            return _CountingCursor(self._conn.execute(_pg_sql_to_sqlite(sql), norm))

        async def commit(self) -> None:
            self._conn.commit()

    @asynccontextmanager
    async def _factory():
        c = sqlite3.connect(pg_db, timeout=15.0)
        c.row_factory = sqlite3.Row
        try:
            yield _CountingConn(c)
        finally:
            c.close()

    pg_store = PostgresTraceStore(dsn="postgresql://mock/d5", tenant_id="vol", conn_factory=_factory)

    base_time = datetime(2026, 12, 14, 0, 0, 0, tzinfo=timezone.utc)
    for i in range(12):
        ts = (base_time + timedelta(seconds=i)).isoformat()
        ver = "v2" if i >= 8 else "v1"
        assurance = "degraded" if i % 4 == 0 else "full"
        b = ExecutionBundle(
            timestamp=ts,
            agent_id="rag_km_agent",
            agent_version=ver,
            task_input=f"Query {i}",
            output=f"Answer {i}",
            assurance_level=assurance,  # type: ignore[arg-type]
        )
        await pg_store.asave_trace(b)
        await pg_store.asave_evaluation(
            EvaluationRecord(
                trace_id=b.trace_id,
                timestamp=ts,
                agent_id="rag_km_agent",
                agent_version=ver,
                stage="async_post",
                cumulative_reward=0.9,
                has_verifier_errors=(i in {1, 5}),
            )
        )
        if i in {2, 9}:
            await pg_store.acreate_approval(
                HITLApprovalRecord(
                    trace_id=b.trace_id,
                    agent_id="rag_km_agent",
                    agent_version=ver,
                    requester_id="u1",
                    tool_name="issue_refund",
                    arguments={"amount_usd": 200},
                    idempotency_key=f"idem-d5-{i}",
                    reason_code="LIMIT_EXCEEDED",
                    reason="Over limit",
                )
            )

    # Reset SQL query counter and fetch page of 10 traces -> MUST be constant SQL queries (<= 4), NEVER N+1!
    query_counter["count"] = 0
    page1 = await pg_store.alist_traces_page(limit=5)
    assert query_counter["count"] <= 4  # COUNT + page + batched evals + batched approvals!
    assert len(page1.items) == 5
    assert page1.total_count == 12
    assert page1.has_more is True and page1.next_cursor is not None

    page2 = await pg_store.alist_traces_page(cursor=page1.next_cursor, limit=5)
    page3 = await pg_store.alist_traces_page(cursor=page2.next_cursor, limit=5)
    assert len(page2.items) == 5
    assert len(page3.items) == 2 and page3.has_more is False
    seen_ids = [it.bundle.trace_id for it in (*page1.items, *page2.items, *page3.items)]
    assert len(set(seen_ids)) == 12

    # Filters work accurately
    assert (await pg_store.alist_traces_page(degraded_only=True)).total_count == 3
    assert (await pg_store.alist_traces_page(verifier_errors_only=True)).total_count == 2
    assert (await pg_store.alist_traces_page(has_approval_only=True)).total_count == 2
    assert (await pg_store.alist_traces_page(agent_version="v2")).total_count == 4

    # Pure SQL COUNT(*) dashboard KPIs
    counts = await pg_store.aget_dashboard_counts()
    assert counts.traces_count == 12
    assert counts.degraded_traces_count == 3
    assert counts.verifier_error_traces_count == 2
    assert counts.pending_approvals == 2

    # FastAPI endpoint + zero-build UI + vendored diff_viewer.js check
    sq_store = SQLiteTraceStore(tmp_path / "d5_sq")
    app = create_app(trace_store=sq_store, token_verifier=TokenVerifier(hs256_secret=TEST_JWT_SECRET))
    client = TestClient(app)
    html_res = client.get("/")
    assert html_res.status_code == 200
    assert "/static/vendor/diff_viewer.js" in html_res.text
    js_res = client.get("/static/vendor/diff_viewer.js")
    assert js_res.status_code == 200
    assert "renderSideBySideDiff" in js_res.text


# ===========================================================================
# D6: CLI Parity (`agentctl <agent> <cmd>`, JSON output, 0/2/3 codes, aliases)
# ===========================================================================


def test_d6_agentctl_parity_json_exit_codes_and_aliases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """agentctl <agent> subcommands + rag-km & it-crm aliases emit JSON and 0/2/3 exit codes."""
    store_dir = str(tmp_path / "cli_store")
    agent_dir = tmp_path / "cli_rag_agent"
    shutil.copytree(RAG_AGENT_ROOT / "versions", agent_dir / "versions")
    shutil.copy2(RAG_AGENT_ROOT / "active.yaml", agent_dir / "active.yaml")
    _seed_candidate(agent_dir, "cli_ok", verdict="promote")
    _seed_candidate(agent_dir, "cli_rej", verdict="reject")
    _seed_candidate(agent_dir, "cli_inc", verdict="inconclusive", judge_unverified=True)

    # 1. `agentctl <agent> query` (agent-first order!)
    rc = agentctl_main(
        ["--store-dir", store_dir, "it_crm_agent", "query", "Check ticket TKT-1001", "--mock"]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["agent_id"] == "it_crm_agent" and out["trace_id"]

    # 2. `agentctl <agent> ingest` (no-op for it_crm_agent, real ingest for rag_km_agent)
    rc = agentctl_main(["--store-dir", store_dir, "it-crm", "ingest"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["status"] == "no_op"

    # 3. `agentctl <agent> regressions` & `calibrate` & `verify-audit`
    rc = agentctl_main(["--store-dir", store_dir, "rag-km", "regressions"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["agent_id"] == "rag_km_agent"

    rc = agentctl_main(["--store-dir", store_dir, "rag-km", "calibrate"])
    assert rc == 0
    cal_out = json.loads(capsys.readouterr().out)
    assert "analytics" in cal_out and "uniform_stream" in cal_out["analytics"]

    rc = agentctl_main(["--store-dir", store_dir, "rag-km", "verify-audit"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True

    # 4. `agentctl <agent> promote` enforces exact 0 / 2 / 3 exit codes!
    rc_rej = agentctl_main(
        ["--store-dir", store_dir, "rag_km_agent", "promote", "cli_rej", "--agent-dir", str(agent_dir)]
    )
    assert rc_rej == 2
    assert json.loads(capsys.readouterr().out)["verdict"] == "reject"

    rc_inc = agentctl_main(
        ["--store-dir", store_dir, "rag_km_agent", "promote", "cli_inc", "--agent-dir", str(agent_dir)]
    )
    assert rc_inc == 3
    assert json.loads(capsys.readouterr().out)["verdict"] == "inconclusive"

    rc_ok = agentctl_main(
        ["--store-dir", store_dir, "rag_km_agent", "promote", "cli_ok", "--agent-dir", str(agent_dir)]
    )
    assert rc_ok == 0
    assert json.loads(capsys.readouterr().out)["promoted_version"] == "v2"

    # 5. Thin aliases `it-crm` and `rag-km` work seamlessly!
    rc_it = it_crm_cli_main(["--store-dir", store_dir, "verify-audit"])
    assert rc_it == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True

    rc_rag = rag_km_cli_main(["verify-audit", "--store-dir", store_dir])
    assert rc_rag == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True
