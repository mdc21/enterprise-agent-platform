"""Phase 5d Acceptance Tests — WS5 (Multi-Turn), WS6 (Evidence Packs), WS7 (Ops & RLS)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from agents.helpdesk_triage_agent.plugin import (
    HelpdeskTriageAdapter,
    HelpdeskTriageAgent,
    load_helpdesk_bundle,
)
from eval_framework.contract_kit import verify_environment_adapter_contract
from eval_framework.enterprise_ops import (
    OIDCGroupRoleMapper,
    Phase5CapacityTarget,
    RLSSessionGuard,
    SCIMProvisioner,
    SCIMUserRecord,
    TenantPolicyConfig,
    TenantQuotaTracker,
    run_sqlite_backup_restore_drill,
)
from eval_framework.evidence_pack import (
    ConfiguredKMSKeySigner,
    LocalEd25519KeySigner,
    build_evidence_pack,
    render_evidence_pack_html,
    verify_evidence_pack,
)
from eval_framework.llm_gateway import CrossModelIsolationError
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.registry import AgentRegistry
from eval_framework.schemas import (
    ExecutionBundle,
    ToolCallRecord,
    validate_schema_version,
)
from eval_framework.simulation import (
    LLMUserSimulator,
    RuleBasedUserSimulator,
    ScenarioSpec,
    ScriptedUserSimulator,
    SessionRecord,
    compute_simulator_validity,
    evaluate_session_trajectory,
    localize_first_bad_turn,
    session_transcript_hash,
    upgrade_bundle_v1_to_v2,
)
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import VerifierEngine, VerifierRegistry
from tests.fixtures import FakeClock, ScriptedGateway

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Phase 5 WS5: Multi-Turn Sessions & User Simulation (T5-WS5-1 .. T5-WS5-4)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-WS5-1")
def test_t5_ws5_1_schema_v2_session_record_and_v1_upgrade() -> None:
    assert validate_schema_version("2.0") == "2.0"
    v1_dict = {"agent_id": "rag_km_agent", "agent_version": "v1", "task_input": "q"}
    upgraded = upgrade_bundle_v1_to_v2(v1_dict)
    assert upgraded["schema_version"] == "2.0"
    eb = ExecutionBundle.model_validate(upgraded)
    sess = SessionRecord(
        agent_id="helpdesk_triage_agent",
        agent_version="v1",
        goal="Reset MFA",
        turns=[eb],
        goal_completed=True,
        session_reward=1.0,
    )
    assert sess.schema_version == "2.0" and len(sess.turns) == 1


@pytest.mark.acceptance("T5-WS5-2")
@pytest.mark.asyncio
async def test_t5_ws5_2_user_simulators_seeded_reproducible_and_isolated(tmp_path: Path) -> None:
    sc = ScenarioSpec(
        scenario_id="sc1",
        persona="Engineer",
        goal="Unblock SSO",
        hidden_facts={"device_id": "DEV-101", "error_code": "SSO-401"},
        max_turns=3,
        env_seed=42,
    )
    sim1 = ScriptedUserSimulator(["My DEV-101 cannot sign in", "Error is SSO-401"], seed=42)
    sim2 = ScriptedUserSimulator(["My DEV-101 cannot sign in", "Error is SSO-401"], seed=42)
    m1 = [await sim1.next_user_message(turn_index=i, history=[], scenario=sc) for i in range(2)]
    m2 = [await sim2.next_user_message(turn_index=i, history=[], scenario=sc) for i in range(2)]
    assert m1 == m2

    rb = RuleBasedUserSimulator(seed=42)
    assert "Unblock SSO" in (await rb.next_user_message(turn_index=0, history=[], scenario=sc) or "")

    b = load_helpdesk_bundle("v1")
    same_family_b = b.model_copy(
        update={
            "manifest": b.manifest.model_copy(
                update={
                    "model_routing": b.manifest.model_routing.model_copy(
                        update={"simulator_model": b.manifest.model_routing.generator_model}
                    )
                }
            )
        }
    )
    with pytest.raises(CrossModelIsolationError):
        LLMUserSimulator(llm_gateway=ScriptedGateway(), agent_bundle=same_family_b)

    strict_b = b.model_copy(
        update={
            "manifest": b.manifest.model_copy(
                update={
                    "model_routing": b.manifest.model_routing.model_copy(
                        update={
                            "generator_model": "groq/llama-3.1-8b",
                            "fast_judge_model": "gemini/gemini-3.5-flash-lite",
                            "cross_model_judge_model": "anthropic/claude-3-5-haiku",
                            "simulator_model": "groq/mistral-7b",
                            "strict_simulator_provider_isolation": True,
                        }
                    )
                }
            )
        }
    )
    with pytest.raises(CrossModelIsolationError, match="Strict UserSimulator provider isolation"):
        LLMUserSimulator(llm_gateway=ScriptedGateway(), agent_bundle=strict_b)


@pytest.mark.acceptance("T5-WS5-3")
def test_t5_ws5_3_trajectory_loops_first_bad_turn_and_simulator_validity() -> None:
    t0 = ExecutionBundle(
        agent_id="helpdesk_triage_agent",
        agent_version="v1",
        turn_index=0,
        task_input="help",
        output="ok",
        tool_calls=[ToolCallRecord(tool_name="inspect_device", arguments={"device_id": "DEV-1"})],
    )
    t1 = ExecutionBundle(
        agent_id="helpdesk_triage_agent",
        agent_version="v1",
        turn_index=1,
        task_input="retry",
        output="failed",
        tool_calls=[
            ToolCallRecord(tool_name="inspect_device", arguments={"device_id": "DEV-1"}, error="timeout"),
            ToolCallRecord(tool_name="inspect_device", arguments={"device_id": "DEV-1"}),
        ],
    )
    sess = SessionRecord(
        agent_id="helpdesk_triage_agent",
        agent_version="v1",
        goal="Unblock",
        turns=[t0, t1],
        goal_completed=False,
    )
    res = {r.verifier_id: r for r in evaluate_session_trajectory(sess)}
    assert res["session_loop_and_redundancy"].passed is False
    bad_idx, cause = localize_first_bad_turn(sess)
    assert bad_idx == 1 and cause == "TOOL"

    val = compute_simulator_validity([sess], [sess])
    assert val["validity_score"] == 1.0


@pytest.mark.acceptance("T5-WS5-4")
@pytest.mark.asyncio
async def test_t5_ws5_4_helpdesk_triage_agent_passes_contract_and_scenario(tmp_path: Path) -> None:
    reg = AgentRegistry()
    assert "helpdesk_triage_agent" in reg.list_ids()
    await verify_environment_adapter_contract(lambda: HelpdeskTriageAdapter(), {})

    b = load_helpdesk_bundle("v1")
    store = SQLiteTraceStore(tmp_path / "s")
    gate = OnlineGateMiddleware(VerifierEngine(VerifierRegistry(), trace_store=store), store)
    agent = HelpdeskTriageAgent(online_gate=gate, bundle=b)
    ad = HelpdeskTriageAdapter()
    ad.setup({})
    sc = ScenarioSpec(scenario_id="sc_pass", persona="Eng", goal="SSO-401", max_turns=3, env_seed=7)
    sim = ScriptedUserSimulator(["DEV-101 hits SSO-401 temp pass needed"], seed=7)
    sess = await agent.run_scenario(sc, simulator=sim, tools=ad.get_tools())
    assert sess.goal_completed is True and sess.session_reward == 1.0
    assert session_transcript_hash(sess)


# ---------------------------------------------------------------------------
# Phase 5 WS6: Signed Audit Evidence Packs (T5-WS6-1 .. T5-WS6-3)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-WS6-1")
def test_t5_ws6_1_evidence_pack_contains_digests_gate_chain_and_controls() -> None:
    pack = build_evidence_pack(
        agent_id="rag_km_agent",
        agent_version="v2",
        artifact_digests={"bundle_digest": "abc", "evaluator_digest": "def"},
        gate_report={"verdict": "promote", "reward_delta": 0.11},
        calibration_status={"unverified_verifiers": []},
        approvals=[{"approval_id": "ap-1", "approved_by": "mgr1"}],
        attribution_summary={"INSTRUCTION": 4},
        deployment_timeline=[{"stage_pct": 100, "actor": "adm1"}],
        incident_rollback_records=[],
        redaction_summary={"redacted_emails": 3},
        audit_chain_verification={"valid": True, "db_events": 12},
    )
    assert pack.pack_id.startswith("pack-")
    assert pack.artifact_digests["evaluator_digest"] == "def"
    assert pack.audit_chain_verification["valid"] is True
    assert any(m["control_id"] == "GOVERN-1.2" for m in pack.control_mappings)


@pytest.mark.acceptance("T5-WS6-2")
def test_t5_ws6_2_evidence_pack_excludes_raw_payloads_unless_approved() -> None:
    with pytest.raises(PermissionError, match="approval_id"):
        build_evidence_pack(
            agent_id="rag_km_agent",
            agent_version="v1",
            artifact_digests={},
            gate_report={},
            calibration_status={},
            approvals=[],
            attribution_summary={},
            deployment_timeline=[],
            incident_rollback_records=[],
            redaction_summary={},
            audit_chain_verification={"valid": True},
            include_raw_payloads=True,
        )
    safe_pack = build_evidence_pack(
        agent_id="rag_km_agent",
        agent_version="v1",
        artifact_digests={},
        gate_report={},
        calibration_status={},
        approvals=[],
        attribution_summary={},
        deployment_timeline=[],
        incident_rollback_records=[],
        redaction_summary={},
        audit_chain_verification={"valid": True},
        legal_hold=True,
    )
    assert safe_pack.raw_payloads_included is False and safe_pack.raw_payloads == []
    assert safe_pack.legal_hold is True


@pytest.mark.acceptance("T5-WS6-3")
def test_t5_ws6_3_kms_signing_offline_verify_tamper_detection_and_html(tmp_path: Path) -> None:
    signer = LocalEd25519KeySigner()
    pack = build_evidence_pack(
        agent_id="it_crm_agent",
        agent_version="v2",
        artifact_digests={"bundle": "123"},
        gate_report={"verdict": "promote"},
        calibration_status={},
        approvals=[],
        attribution_summary={},
        deployment_timeline=[],
        incident_rollback_records=[],
        redaction_summary={},
        audit_chain_verification={"valid": True},
        signer=signer,
        replay_kit={"seed": 42, "verdict": "promote"},
    )
    ok, errs = verify_evidence_pack(pack)
    assert ok is True and errs == []

    # verify-pack CLI works offline and fails on tampered JSON
    pack_path = tmp_path / "pack.json"
    pack_path.write_text(pack.model_dump_json(indent=2), encoding="utf-8")
    cli_ok = subprocess.run(
        [sys.executable, "-m", "eval_framework.agentctl", "verify-pack", str(pack_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_ok.returncode == 0

    tampered = pack.model_copy(update={"gate_report": {"verdict": "tampered"}})
    t_path = tmp_path / "tampered.json"
    t_path.write_text(tampered.model_dump_json(indent=2), encoding="utf-8")
    cli_bad = subprocess.run(
        [sys.executable, "-m", "eval_framework.agentctl", "verify-pack", str(t_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_bad.returncode == 2

    # Config-driven KMS adapter verification
    kms_signer = ConfiguredKMSKeySigner(
        provider="aws_kms",
        key_ref="arn:aws:kms:us-east-1:111122223333:key/demo",
        sign_fn=lambda data: b"kms-sig-" + data,
        verify_fn=lambda data, sig: sig == b"kms-sig-" + data,
    )
    kms_pack = build_evidence_pack(
        agent_id="it_crm_agent",
        agent_version="v2",
        artifact_digests={},
        gate_report={},
        calibration_status={},
        approvals=[],
        attribution_summary={},
        deployment_timeline=[],
        incident_rollback_records=[],
        redaction_summary={},
        audit_chain_verification={},
        signer=kms_signer,
    )
    assert verify_evidence_pack(kms_pack, signer=kms_signer)[0] is True
    html_doc = render_evidence_pack_html(pack)
    assert "NIST AI RMF" in html_doc and pack.pack_id in html_doc


# ---------------------------------------------------------------------------
# Phase 5 WS7: Enterprise Ops, RLS, OIDC/SCIM & Helm (T5-WS7-1 .. T5-WS7-4)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-WS7-1")
def test_t5_ws7_1_postgres_rls_migration_and_negative_tenant_isolation() -> None:
    rls_src = (
        REPO_ROOT / "packages/eval_framework/migrations/versions/0003_phase5_multitenant_rls_sessions.py"
    ).read_text(encoding="utf-8")
    assert "ENABLE ROW LEVEL SECURITY" in rls_src
    assert "CREATE POLICY p_tenant_isolation" in rls_src
    assert "app.current_tenant_id" in rls_src

    with pytest.raises(PermissionError, match="RLS policy denied"):
        RLSSessionGuard.assert_tenant_row_access("tenant_a", "tenant_b")


@pytest.mark.acceptance("T5-WS7-2")
def test_t5_ws7_2_tenant_quotas_residency_oidc_groups_and_scim() -> None:
    tracker = TenantQuotaTracker()
    tracker.set_policy(TenantPolicyConfig(tenant_id="eu_bank", data_residency="eu", daily_trace_quota=2))
    tracker.record_trace_usage("eu_bank", cost_usd=0.01)
    tracker.record_trace_usage("eu_bank", cost_usd=0.01)
    with pytest.raises(PermissionError, match="budget_exceeded"):
        tracker.record_trace_usage("eu_bank", cost_usd=0.01)
    with pytest.raises(PermissionError, match="Residency violation"):
        tracker.check_residency("eu_bank", "us")

    mapper = OIDCGroupRoleMapper()
    assert set(mapper.map_claims({"groups": ["eval-reviewers"]})) == {"reviewer", "internal"}

    scim = SCIMProvisioner()
    scim.upsert_user(SCIMUserRecord(user_id="u1", email="u1@bank.eu", groups=["eval-reviewers"]))
    assert scim.deactivate_user("u1") is True and scim.get_user("u1").active is False  # type: ignore[union-attr]


@pytest.mark.acceptance("T5-WS7-3")
def test_t5_ws7_3_helm_chart_security_alerts_and_supply_chain_ci() -> None:
    helm_dir = REPO_ROOT / "infra/helm/enterprise-agent-platform"
    chart = yaml.safe_load((helm_dir / "Chart.yaml").read_text(encoding="utf-8"))
    vals = yaml.safe_load((helm_dir / "values.yaml").read_text(encoding="utf-8"))
    assert chart["name"] == "enterprise-agent-platform"
    assert vals["securityContext"]["runAsNonRoot"] is True
    assert vals["postgres"]["rlsEnabled"] is True

    alerts_txt = (helm_dir / "templates/prometheus-alerts.yaml").read_text(encoding="utf-8")
    for alert in ("EvalIngestLagHigh", "EvalWorkerQueueDepthHigh", "EvalJudgeErrorRateHigh", "EvalCanaryRollbackTriggered"):
        assert alert in alerts_txt

    ci_txt = (REPO_ROOT / ".github/workflows/supply_chain_ci.yml").read_text(encoding="utf-8")
    assert "cyclonedx" in ci_txt and "cosign" in ci_txt and "trivy" in ci_txt


@pytest.mark.acceptance("T5-WS7-4")
def test_t5_ws7_4_backup_restore_drill_rpo_rto_and_capacity_targets(tmp_path: Path) -> None:
    clock = FakeClock()
    src = tmp_path / "src_store"
    st = SQLiteTraceStore(src)
    st.save_trace(ExecutionBundle(agent_id="rag_km_agent", agent_version="v1", task_input="q", output="a"))
    st.log_audit_event("drill_seed", {"ok": True})

    report = run_sqlite_backup_restore_drill(
        source_store_dir=src,
        backup_dir=tmp_path / "backup",
        restore_dir=tmp_path / "restored",
        simulated_rpo_seconds=120.0,
        clock=clock.monotonic,
    )
    assert report.meets_targets is True and report.audit_chain_valid is True
    assert report.rpo_seconds <= 900.0 and report.rto_seconds <= 3600.0

    cap = Phase5CapacityTarget()
    assert cap.traces_per_day_target >= 50_000 and cap.rpo_max_seconds == 900
    assert json.loads(cap.model_dump_json())["rto_max_seconds"] == 3600
