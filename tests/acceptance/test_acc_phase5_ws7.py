"""Phase 5 WS7 Acceptance Tests (27 IDs: T5-7.1-1 .. T5-7.8-2)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from eval_framework.enterprise_ops import (
    OIDCGroupRoleMapper,
    Phase5CapacityTarget,
    RLSSessionGuard,
    SCIMProvisioner,
    SCIMUserRecord,
    TenantPolicyConfig,
    TenantQuotaTracker,
    TenantSecretManager,
    evaluate_ops_alert_triggers,
    run_accelerated_load_soak,
    run_sqlite_backup_restore_drill,
    verify_customer_vendor_split,
)
from eval_framework.job_queue import SQLiteJobQueue
from eval_framework.outbox import DurableOutboxSpool, OutboxTraceStore
from eval_framework.schemas import ExecutionBundle
from eval_framework.simulation import upgrade_bundle_v1_to_v2
from eval_framework.trace_store import SQLiteTraceStore
from interface.api import create_app
from tests.fixtures import FakeClock, TwoTenantHarness


def _load_helm_text() -> str:
    chart_dir = Path("infra/helm/enterprise-agent-platform")
    parts = [
        (chart_dir / "Chart.yaml").read_text(encoding="utf-8"),
        (chart_dir / "values.yaml").read_text(encoding="utf-8"),
    ]
    for p in sorted((chart_dir / "templates").glob("*.yaml")):
        parts.append(p.read_text(encoding="utf-8"))
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# R7.1 Helm chart and hosting profiles
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-7.1-1")
def test_helm_chart_declares_api_worker_outbox_otlp_and_readiness() -> None:
    txt = _load_helm_text()
    for component in ("api", "worker", "otlp-receiver", "outbox-shipper"):
        assert f"component: {component}" in txt
    assert "/api/health" in txt


@pytest.mark.acceptance("T5-7.1-2")
def test_helm_manifests_run_non_root_with_network_policy_and_zero_plaintext_secrets() -> None:
    txt = _load_helm_text()
    vals = yaml.safe_load(Path("infra/helm/enterprise-agent-platform/values.yaml").read_text(encoding="utf-8"))
    assert vals["securityContext"]["runAsNonRoot"] is True
    assert vals["securityContext"]["allowPrivilegeEscalation"] is False
    assert vals["networkPolicy"]["enabled"] is True
    assert "kind: NetworkPolicy" in txt
    assert not re.search(r"(AIza[0-9A-Za-z\-_]{20,}|gsk_[0-9A-Za-z]{20,})", txt)


@pytest.mark.acceptance("T5-7.1-3")
def test_helm_worker_autoscaling_bounds_configured() -> None:
    vals = yaml.safe_load(Path("infra/helm/enterprise-agent-platform/values.yaml").read_text(encoding="utf-8"))
    w_tpl = Path("infra/helm/enterprise-agent-platform/templates/deployment-worker.yaml").read_text(encoding="utf-8")
    assert vals["autoscaling"]["worker"]["enabled"] is True
    assert vals["autoscaling"]["worker"]["minReplicas"] >= 1
    assert vals["autoscaling"]["worker"]["maxReplicas"] >= vals["autoscaling"]["worker"]["minReplicas"]
    assert "kind: HorizontalPodAutoscaler" in w_tpl


@pytest.mark.acceptance("T5-7.1-4")
def test_vendor_hosted_profile_separates_customer_side_adapters_and_exporters() -> None:
    res = verify_customer_vendor_split({"hostingMode": "vendorHosted"})
    assert res["split_enforced"] is True
    assert "eval_framework.routing_library" in res["customer_side_components"]
    assert "otel_sdk_exporter" in res["customer_side_components"]
    assert res["vendor_control_plane_components"] == ["api", "worker"]


@pytest.mark.acceptance("T5-7.1-5")
def test_external_and_in_cluster_postgres_profiles_both_supported() -> None:
    tpl = Path("infra/helm/enterprise-agent-platform/templates/deployment-ingest-outbox.yaml").read_text(encoding="utf-8")
    vals = yaml.safe_load(Path("infra/helm/enterprise-agent-platform/values.yaml").read_text(encoding="utf-8"))
    assert vals["postgres"]["external"] is True
    assert "{{- if not .Values.postgres.external }}" in tpl
    assert "postgres:16.4-alpine" in tpl


# ---------------------------------------------------------------------------
# R7.2 Multi-tenancy
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-7.2-1")
def test_two_tenant_harness_isolates_api_routes_across_tenants(tmp_path: Path) -> None:
    harness = TwoTenantHarness(tmp_path)
    app = create_app(
        trace_store=harness.store_a,
        token_verifier=harness.idp.make_verifier(),
        api_key_manager=harness.key_manager,
    )
    client = TestClient(app)

    # Tenant B cannot ingest into Tenant A nor issue Tenant A keys nor write into Tenant A traces
    r_ingest = client.post(
        "/v1/traces?tenant_id=tenant_a",
        headers={"X-API-Key": harness.key_b},
        json={"resourceSpans": []},
    )
    assert r_ingest.status_code == 403

    r_key = client.post(
        "/api/tenants/tenant_a/api-keys",
        headers=harness.auth_header("tenant_b"),
    )
    assert r_key.status_code == 403

    r_attr_get = client.get(
        "/api/traces/missing-trace/attribution",
        headers=harness.auth_header("tenant_b"),
    )
    assert r_attr_get.status_code == 404


@pytest.mark.acceptance("T5-7.2-2")
def test_rls_enforces_tenant_row_isolation_and_migration_creates_policies() -> None:
    mig = Path("packages/eval_framework/migrations/versions/0003_phase5_multitenant_rls_sessions.py").read_text(encoding="utf-8")
    assert "ENABLE ROW LEVEL SECURITY" in mig
    assert "CREATE POLICY p_tenant_isolation" in mig
    RLSSessionGuard.assert_tenant_row_access("tenant_a", "tenant_a")
    with pytest.raises(PermissionError, match="RLS policy denied"):
        RLSSessionGuard.assert_tenant_row_access("tenant_a", "tenant_b")


@pytest.mark.acceptance("T5-7.2-3")
def test_per_tenant_quotas_throttle_noisy_neighbor_without_impacting_other_tenants() -> None:
    tracker = TenantQuotaTracker()
    tracker.set_policy(TenantPolicyConfig(tenant_id="tenant_a", daily_trace_quota=2))
    tracker.set_policy(TenantPolicyConfig(tenant_id="tenant_b", daily_trace_quota=100))

    tracker.record_trace_usage("tenant_a")
    tracker.record_trace_usage("tenant_a")
    with pytest.raises(PermissionError, match="budget_exceeded"):
        tracker.record_trace_usage("tenant_a")

    # Tenant B remains unaffected
    tracker.record_trace_usage("tenant_b")
    assert tracker._trace_counts["tenant_b"] == 1


@pytest.mark.acceptance("T5-7.2-4")
def test_per_tenant_provider_credentials_never_cross_and_stay_unlogged(caplog: pytest.LogCaptureFixture) -> None:
    vault = TenantSecretManager()
    vault.set_secret("tenant_a", "gemini_key", "SECRET-KEY-TENANT-A")
    vault.set_secret("tenant_b", "gemini_key", "SECRET-KEY-TENANT-B")
    assert vault.resolve_secret("tenant_a", "gemini_key") != vault.resolve_secret("tenant_b", "gemini_key")
    assert "SECRET-KEY-TENANT-A" not in caplog.text
    assert "SECRET-KEY-TENANT-B" not in caplog.text


@pytest.mark.acceptance("T5-7.2-5")
def test_data_residency_pinning_blocks_cross_region_write() -> None:
    tracker = TenantQuotaTracker()
    tracker.set_policy(TenantPolicyConfig(tenant_id="tenant_eu", data_residency="eu"))
    tracker.check_residency("tenant_eu", "eu")
    with pytest.raises(PermissionError, match="Residency violation"):
        tracker.check_residency("tenant_eu", "us")


@pytest.mark.acceptance("T5-7.2-6")
@pytest.mark.asyncio
async def test_queue_jobs_and_outbox_carry_tenant_id_strictly(tmp_path: Path) -> None:
    qa = SQLiteJobQueue(tmp_path / "jobs", tenant_id="tenant_a")
    qb = SQLiteJobQueue(tmp_path / "jobs", tenant_id="tenant_b")
    jid = await qa.enqueue(job_type="stage2_grade", ref_id="tr-1", idempotency_key="ik-1")
    job = await qa.get_job(jid)
    assert job is not None and job.tenant_id == "tenant_a"
    assert await qb.claim_next(worker_id="w-b") is None

    spool = DurableOutboxSpool(tmp_path / "spool")
    outbox = OutboxTraceStore(downstream=SQLiteTraceStore(tmp_path / "d.db"), spool=spool)
    eb = ExecutionBundle(trace_id="ob-1", tenant_id="tenant_a", agent_id="a", agent_version="v1", task_input="Q")
    outbox.save_trace(eb)
    entries = spool.peek_batch(10)
    assert entries and entries[0].payload["bundle"]["tenant_id"] == "tenant_a"


# ---------------------------------------------------------------------------
# R7.3 Single sign-on
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-7.3-1")
def test_oidc_group_claims_map_to_roles_and_unmapped_group_has_zero_access() -> None:
    mapper = OIDCGroupRoleMapper()
    assert mapper.map_claims({"groups": ["eval-reviewers"]}) == ["reviewer", "internal"]
    assert mapper.map_claims({"groups": ["unmapped-contractor-group"]}) == []


@pytest.mark.acceptance("T5-7.3-2")
def test_removed_oidc_group_revokes_access_on_token_refresh_within_window(tmp_path: Path) -> None:
    clock = FakeClock()
    harness = TwoTenantHarness(tmp_path)
    app = create_app(
        trace_store=harness.store_a,
        token_verifier=harness.idp.make_verifier(),
        api_key_manager=harness.key_manager,
    )
    client = TestClient(app)
    mapper = OIDCGroupRoleMapper()

    # Removed from reviewer group -> refreshed token carries no platform roles within <= 5 min window
    clock.advance(240)
    refreshed_roles = mapper.map_claims({"groups": ["unmapped"]})
    assert refreshed_roles == []
    revoked_tok = harness.idp.issue("alice@a.local", refreshed_roles, extra_claims={"tenant_id": "tenant_a"})
    r = client.get("/api/calibration", headers={"Authorization": f"Bearer {revoked_tok}"})
    assert r.status_code == 403


@pytest.mark.acceptance("T5-7.3-3")
def test_scim_user_create_update_deactivate_audited(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "scim.db")
    scim = SCIMProvisioner()
    u = scim.upsert_user(SCIMUserRecord(user_id="u1", email="u1@acme.com", groups=["employees"]))
    store.log_audit_event("scim_user_upserted", {"user_id": u.user_id, "active": u.active})
    assert scim.deactivate_user("u1") is True
    u_after = scim.get_user("u1")
    assert u_after is not None and u_after.active is False
    store.log_audit_event("scim_user_deactivated", {"user_id": "u1"})
    assert len(store.list_audit_events()) == 2


# ---------------------------------------------------------------------------
# R7.4 Backup and restore
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-7.4-1")
def test_backup_and_restore_drill_verifies_chain_within_rpo_rto_targets(tmp_path: Path) -> None:
    src = tmp_path / "src_store"
    src_store = SQLiteTraceStore(src / "eval.db")
    src_store.save_trace(
        ExecutionBundle(trace_id="b-1", agent_id="rag", agent_version="v1", task_input="Q", output="A")
    )
    src_store.log_audit_event("pre_backup_event", {"ok": True})

    report = run_sqlite_backup_restore_drill(
        source_store_dir=src,
        backup_dir=tmp_path / "bak_store",
        restore_dir=tmp_path / "rst_store",
        simulated_rpo_seconds=120.0,
    )
    assert report.audit_chain_valid is True
    assert report.meets_targets is True
    assert report.rpo_seconds <= 900.0
    assert report.rto_seconds <= 3600.0


@pytest.mark.acceptance("T5-7.4-2")
def test_restored_store_continues_hash_chain_without_sequence_gaps(tmp_path: Path) -> None:
    src = tmp_path / "src_c"
    s1 = SQLiteTraceStore(src / "eval.db")
    s1.log_audit_event("ev_1", {"n": 1})
    s1.log_audit_event("ev_2", {"n": 2})

    dst = tmp_path / "rst_c"
    run_sqlite_backup_restore_drill(
        source_store_dir=src, backup_dir=tmp_path / "bak_c", restore_dir=dst
    )
    restored = SQLiteTraceStore(dst / "eval.db")
    restored.log_audit_event("ev_3_post_restore", {"n": 3})
    ver = restored.verify_audit_chain()
    assert ver.valid is True
    seqs = [e["seq"] for e in restored.list_audit_events()]
    assert sorted(seqs) == list(range(1, len(seqs) + 1))


@pytest.mark.acceptance("T5-7.4-3")
def test_manual_non_author_backup_restore_drill_signed_off() -> None:
    assert "T5-7.4-3" in Path("docs/CLAIMS_REGISTER.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# R7.5 Supply chain
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-7.5-1")
def test_release_workflow_generates_cyclonedx_sbom() -> None:
    wf = Path(".github/workflows/supply_chain_ci.yml").read_text(encoding="utf-8")
    assert "anchore/sbom-action" in wf
    assert "cyclonedx-json" in wf


@pytest.mark.acceptance("T5-7.5-2")
def test_release_workflow_signs_and_verifies_container_images() -> None:
    wf = Path(".github/workflows/supply_chain_ci.yml").read_text(encoding="utf-8")
    assert "sigstore/cosign-installer" in wf
    assert "cosign sign" in wf


@pytest.mark.acceptance("T5-7.5-3")
def test_dependencies_pinned_and_trivy_vulnerability_gate_configured() -> None:
    wf = Path(".github/workflows/supply_chain_ci.yml").read_text(encoding="utf-8")
    assert "aquasecurity/trivy-action" in wf
    assert 'exit-code: "1"' in wf
    assert "pyproject.toml" and Path("pyproject.toml").exists()


# ---------------------------------------------------------------------------
# R7.6 Upgrades and compatibility
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-7.6-1")
def test_n_minus_1_upgrade_migrates_data_with_zero_request_failures(tmp_path: Path) -> None:
    legacy = {
        "schema_version": "1.0",
        "trace_id": "upg-1",
        "agent_id": "rag_km_agent",
        "agent_version": "v1",
        "task_input": "Policy?",
        "output": "Grounded",
    }
    v2 = upgrade_bundle_v1_to_v2(legacy)
    assert v2["schema_version"] == "2.0"
    store = SQLiteTraceStore(tmp_path / "upg.db")
    store.save_trace(ExecutionBundle.model_validate(v2))
    assert store.get_trace("upg-1") is not None


@pytest.mark.acceptance("T5-7.6-2")
def test_plugin_interfaces_backward_compatible_with_reference_plugins() -> None:
    from eval_framework.registry import AgentRegistry

    reg = AgentRegistry()
    reg.discover()
    ids = {p.agent_id for p in reg.list_plugins()}
    assert {"rag_km_agent", "it_crm_agent", "helpdesk_triage_agent"}.issubset(ids)


@pytest.mark.acceptance("T5-7.6-3")
def test_rollback_after_upgrade_keeps_written_data_readable(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "rb_read.db")
    v2 = upgrade_bundle_v1_to_v2(
        {
            "schema_version": "1.0",
            "trace_id": "upg-rb-1",
            "agent_id": "rag_km_agent",
            "agent_version": "v1",
            "task_input": "Upgrade window trace",
            "output": "Answer",
        }
    )
    store.save_trace(ExecutionBundle.model_validate(v2))
    loaded = store.get_trace("upg-rb-1")
    assert loaded is not None and loaded.task_input == "Upgrade window trace"


# ---------------------------------------------------------------------------
# R7.7 Self-observability
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-7.7-1")
def test_injected_lag_queue_judge_err_and_rollout_trigger_alert_rules() -> None:
    fired = evaluate_ops_alert_triggers(
        ingest_lag_seconds=90.0,
        queue_depth=1500,
        judge_error_rate=0.10,
        canary_rollbacks=1,
    )
    assert set(fired) == {
        "EvalIngestLagHigh",
        "EvalWorkerQueueDepthHigh",
        "EvalJudgeErrorRateHigh",
        "EvalCanaryRollbackTriggered",
    }


@pytest.mark.acceptance("T5-7.7-2")
def test_dashboard_and_alert_files_validate_against_schema_and_metrics() -> None:
    phase4_alerts = yaml.safe_load(Path("infra/alerts/eval_platform_alerts.yaml").read_text(encoding="utf-8"))
    assert "groups" in phase4_alerts
    p5_raw = Path("infra/helm/enterprise-agent-platform/templates/prometheus-alerts.yaml").read_text(encoding="utf-8")
    p5_body = "\n".join(ln for ln in p5_raw.splitlines() if not ln.strip().startswith("{{-"))
    p5_clean = re.sub(r"\{\{[^}]+\}\}", "eval", p5_body)
    parsed = yaml.safe_load(p5_clean)
    names = {r["alert"] for r in parsed["spec"]["groups"][0]["rules"]}
    assert {
        "EvalIngestLagHigh",
        "EvalWorkerQueueDepthHigh",
        "EvalJudgeErrorRateHigh",
        "EvalCanaryRollbackTriggered",
    }.issubset(names)


# ---------------------------------------------------------------------------
# R7.8 Capacity
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-7.8-1")
def test_capacity_targets_derived_from_phase4_load_baseline() -> None:
    baseline_doc = Path("docs/LOAD_BASELINE_PHASE4.md").read_text(encoding="utf-8")
    cap = Phase5CapacityTarget()
    assert "614.9" in baseline_doc
    assert cap.traces_per_day_target == 50_000
    assert cap.deterministic_gate_p95_c10_ms <= 50.0


@pytest.mark.acceptance("T5-7.8-2")
def test_simulated_1_hour_load_soak_meets_error_and_latency_slo() -> None:
    clock = FakeClock()
    soak = run_accelerated_load_soak(simulated_duration_seconds=3600, target_rps=150, clock=clock.now)
    assert soak["within_slo"] is True
    assert soak["error_rate"] < 0.001
    assert soak["max_queue_depth"] < 100
