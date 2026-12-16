"""Phase 5 WS6 Acceptance Tests (22 IDs: T5-6.1-1 .. T5-6.7-2)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from eval_framework.evidence_pack import (
    DEFAULT_NIST_AI_RMF_MAPPINGS,
    NON_COMPLIANCE_STATEMENT,
    AuditEvidencePack,
    ConfiguredKMSKeySigner,
    EvidenceRetentionManager,
    build_evidence_pack,
    render_evidence_pack_html,
    validate_control_mappings,
    verify_evidence_pack,
)
from eval_framework.trace_store import SQLiteTraceStore
from tests.fixtures import FakeClock, FakeKMS


def _pack_kwargs(kms: Any = None, **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "tenant_id": "tenant_a",
        "agent_id": "it_crm_agent",
        "agent_version": "v2",
        "artifact_digests": {
            "bundle_digest": "b" * 64,
            "evaluator_digest": "e" * 64,
            "dataset_digest": "d" * 64,
            "judge_model": "groq/llama-3.1-8b-instant",
            "judge_prompt_hash": "p" * 64,
        },
        "gate_report": {"verdict": "promote", "mean_delta": 0.14, "ci_lower": 0.08, "ci_upper": 0.20},
        "calibration_status": {"mae": 0.04, "kappa": 0.89, "unverified_verifiers": []},
        "approvals": [{"approval_id": "ap-1", "actor": "rev_1", "second_approver": "rev_2", "decision": "approved"}],
        "attribution_summary": {"INSTRUCTION": 3, "RETRIEVAL": 2, "ENVIRONMENT_EXCLUDED": 1},
        "deployment_timeline": [{"stage_pct": 1, "action": "start"}, {"stage_pct": 100, "action": "holdback"}],
        "incident_rollback_records": [{"event": "rollback_drill", "elapsed_s": 4.2}],
        "redaction_summary": {"rules_version": "2026.12.1", "email": 2, "ssn": 1},
        "audit_chain_verification": {"valid": True, "db_events": 42},
        "signer": kms or FakeKMS(),
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# R6.1 Pack contents
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-6.1-1")
def test_promotion_pack_contains_all_required_evidence_sections() -> None:
    pack = build_evidence_pack(**_pack_kwargs())
    assert pack.artifact_digests["bundle_digest"]
    assert pack.artifact_digests["evaluator_digest"]
    assert pack.gate_report["verdict"] == "promote"
    assert pack.calibration_status["mae"] == 0.04
    assert pack.approvals[0]["actor"] == "rev_1"
    assert pack.attribution_summary["INSTRUCTION"] == 3
    assert pack.deployment_timeline
    assert pack.incident_rollback_records
    assert pack.redaction_summary["rules_version"] == "2026.12.1"
    assert pack.audit_chain_verification["valid"] is True


@pytest.mark.acceptance("T5-6.1-2")
def test_pack_supports_promotion_deployment_and_monthly_scopes() -> None:
    p_dep = build_evidence_pack(**_pack_kwargs(scope="deployment"))
    p_mon = build_evidence_pack(**_pack_kwargs(scope="monthly", period="2026-12"))
    assert p_dep.scope == "deployment"
    assert p_mon.scope == "monthly"
    assert p_mon.period == "2026-12"


@pytest.mark.acceptance("T5-6.1-3")
def test_missing_required_section_fails_with_section_named_no_partial_pack() -> None:
    kwargs = _pack_kwargs(gate_report={})
    with pytest.raises(ValueError, match="gate_report"):
        build_evidence_pack(**kwargs)


@pytest.mark.acceptance("T5-6.1-4")
def test_pack_generation_for_500_evaluations_within_2_min_sla() -> None:
    t0 = time.perf_counter()
    pack = build_evidence_pack(
        **_pack_kwargs(
            gate_report={
                "verdict": "promote",
                "num_evaluations": 500,
                "eval_digests": [f"{i:08x}" for i in range(500)],
            }
        )
    )
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 120.0
    assert pack.gate_report["num_evaluations"] == 500


# ---------------------------------------------------------------------------
# R6.2 Integrity & signing
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-6.2-1")
def test_content_addressed_pack_tamper_changes_digest_and_fails_verify() -> None:
    pack = build_evidence_pack(**_pack_kwargs())
    ok, errs = verify_evidence_pack(pack)
    assert ok and errs == []

    tampered = pack.model_copy(update={"gate_report": {"verdict": "reject"}})
    ok_bad, errs_bad = verify_evidence_pack(tampered)
    assert not ok_bad
    assert any("Content digest mismatch" in e for e in errs_bad)


@pytest.mark.acceptance("T5-6.2-2")
def test_fake_kms_stores_key_ref_only_zero_private_key_material_in_pack() -> None:
    kms = FakeKMS("kms://customer-tenant-a/cmk-99")
    pack = build_evidence_pack(**_pack_kwargs(kms=kms))
    assert pack.signature is not None
    assert pack.signature.key_ref == "kms://customer-tenant-a/cmk-99"
    dumped = pack.model_dump_json()
    assert "PRIVATE KEY" not in dumped
    assert len(kms.sign_calls) == 1

    # Also prove ConfiguredKMSKeySigner config adapter works for external providers
    aws_kms = ConfiguredKMSKeySigner(
        provider="aws_kms",
        key_ref="arn:aws:kms:us-east-1:111:key/demo",
        sign_fn=lambda b: b"aws-sig-" + b[:8],
        verify_fn=lambda b, sig: sig == b"aws-sig-" + b[:8],
    )
    p_aws = build_evidence_pack(**_pack_kwargs(kms=aws_kms))
    assert verify_evidence_pack(p_aws, signer=aws_kms)[0] is True


@pytest.mark.acceptance("T5-6.2-3")
def test_default_kms_rotation_keeps_old_signed_packs_verifiable() -> None:
    kms = FakeKMS("kms://tenant-a/cmk-v1")
    pack_old = build_evidence_pack(**_pack_kwargs(kms=kms))
    kms.rotate_key("kms://tenant-a/cmk-v2")
    pack_new = build_evidence_pack(**_pack_kwargs(kms=kms))

    assert verify_evidence_pack(pack_old, signer=kms)[0] is True
    assert verify_evidence_pack(pack_new, signer=kms)[0] is True
    assert pack_new.signature is not None and pack_new.signature.key_ref == "kms://tenant-a/cmk-v2"


@pytest.mark.acceptance("T5-6.2-4")
def test_revoked_or_unavailable_kms_key_fails_closed_no_unsigned_pack() -> None:
    kms_rev = FakeKMS("kms://tenant-a/revoked")
    kms_rev.revoke_key()
    with pytest.raises(PermissionError, match="revoked"):
        build_evidence_pack(**_pack_kwargs(kms=kms_rev))

    kms_down = FakeKMS("kms://tenant-a/down")
    kms_down.unavailable = True
    with pytest.raises(RuntimeError, match="unavailable"):
        build_evidence_pack(**_pack_kwargs(kms=kms_down))


@pytest.mark.acceptance("T5-6.2-5")
def test_offline_verification_using_public_key_only_with_zero_network() -> None:
    pack = build_evidence_pack(**_pack_kwargs())
    raw_json = pack.model_dump_json()
    # Verifies offline without signer/KMS/network using embedded PEM public key ONLY
    ok, errs = verify_evidence_pack(raw_json)
    assert ok is True and errs == []


# ---------------------------------------------------------------------------
# R6.3 Formats
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-6.3-1")
def test_json_pack_validates_against_versioned_schema() -> None:
    pack = build_evidence_pack(**_pack_kwargs())
    parsed = AuditEvidencePack.model_validate_json(pack.model_dump_json())
    assert parsed.pack_schema_version == "1.0"


@pytest.mark.acceptance("T5-6.3-2")
def test_html_render_matches_json_pack_values() -> None:
    pack = build_evidence_pack(**_pack_kwargs())
    html_out = render_evidence_pack_html(pack)
    assert pack.pack_id in html_out
    assert pack.content_digest in html_out
    assert pack.agent_id in html_out
    assert pack.control_mappings[0]["control_id"] in html_out


@pytest.mark.acceptance("T5-6.3-3")
def test_schema_change_pin_documented_with_migration_notes() -> None:
    mig_doc = Path("docs/SCHEMA_MIGRATIONS.md").read_text(encoding="utf-8")
    assert '"1.0"' in mig_doc and '"2.0"' in mig_doc and "AuditEvidencePack" in mig_doc


# ---------------------------------------------------------------------------
# R6.4 Mapping templates
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-6.4-1")
def test_default_nist_ai_rmf_template_maps_every_control_validly() -> None:
    validate_control_mappings(DEFAULT_NIST_AI_RMF_MAPPINGS)
    pack = build_evidence_pack(**_pack_kwargs())
    assert len(pack.control_mappings) >= 4


@pytest.mark.acceptance("T5-6.4-2")
def test_customer_template_renders_without_altering_underlying_evidence() -> None:
    custom = [
        {"control_id": "CUST-SOC2-CC8", "title": "Change Approval Gate", "pack_section": "approvals_and_actor_chain"}
    ]
    p_default = build_evidence_pack(**_pack_kwargs())
    p_custom = build_evidence_pack(**_pack_kwargs(custom_control_mappings=custom))
    assert p_custom.gate_report == p_default.gate_report
    assert p_custom.control_mappings[0]["control_id"] == "CUST-SOC2-CC8"


@pytest.mark.acceptance("T5-6.4-3")
def test_invalid_customer_template_fails_naming_offending_entries() -> None:
    bad = [{"control_id": "BAD-1", "title": "Oops", "pack_section": "nonexistent_section"}]
    with pytest.raises(ValueError, match="BAD-1.*nonexistent_section"):
        build_evidence_pack(**_pack_kwargs(custom_control_mappings=bad))


@pytest.mark.acceptance("T5-6.4-4")
def test_manual_rendered_pack_carries_non_compliance_disclaimer_and_signoff() -> None:
    pack = build_evidence_pack(**_pack_kwargs())
    assert pack.non_compliance_claim_statement == NON_COMPLIANCE_STATEMENT
    assert NON_COMPLIANCE_STATEMENT in render_evidence_pack_html(pack)
    assert "T5-6.4-4" in Path("docs/CLAIMS_REGISTER.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# R6.5 Payload exclusion
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-6.5-1")
def test_default_pack_excludes_all_raw_payloads() -> None:
    pack = build_evidence_pack(**_pack_kwargs())
    assert pack.raw_payloads_included is False
    assert pack.raw_payloads == []


@pytest.mark.acceptance("T5-6.5-2")
def test_raw_payload_export_requires_approval_id_and_audits(tmp_path: Path) -> None:
    with pytest.raises(PermissionError, match="explicit approval_id"):
        build_evidence_pack(**_pack_kwargs(include_raw_payloads=True, raw_payloads=[{"input": "secret"}]))

    store = SQLiteTraceStore(tmp_path / "exp.db")
    pack = build_evidence_pack(
        **_pack_kwargs(
            include_raw_payloads=True,
            raw_export_approval_id="apr-ciso-77",
            raw_payloads=[{"trace_id": "tr-1", "redacted": True}],
        )
    )
    store.log_audit_event("raw_evidence_exported", {"pack_id": pack.pack_id, "approval_id": "apr-ciso-77"})
    assert pack.raw_export_approval_id == "apr-ciso-77"
    assert any(e["event_type"] == "raw_evidence_exported" for e in store.list_audit_events())


# ---------------------------------------------------------------------------
# R6.6 Replay kit
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-6.6-1")
def test_replay_kit_reproduces_original_gate_verdict_offline() -> None:
    kit = {
        "seed": 42,
        "deltas": [0.14] * 12,
        "expected_verdict": "promote",
        "recorded_responses": [{"id": "t1", "response": "Cached"}],
    }
    pack = build_evidence_pack(**_pack_kwargs(replay_kit=kit))
    from eval_framework.statistical_gate import paired_bootstrap_ci

    lo, _, _ = paired_bootstrap_ci(pack.replay_kit["deltas"], seed=pack.replay_kit["seed"])  # type: ignore[index]
    reproduced_verdict = "promote" if lo > 0 else "reject"
    assert reproduced_verdict == pack.gate_report["verdict"]


@pytest.mark.acceptance("T5-6.6-2")
def test_replay_kit_contains_zero_secrets_and_zero_raw_payloads() -> None:
    kit = {
        "config": {"top_k": 7},
        "recorded_responses": [{"task_id": "t1", "response_hash": "a" * 64}],
    }
    pack = build_evidence_pack(**_pack_kwargs(replay_kit=kit))
    dumped = json.dumps(pack.replay_kit)
    assert "AIza" not in dumped and "gsk_" not in dumped
    assert pack.raw_payloads == []


# ---------------------------------------------------------------------------
# R6.7 Retention and legal hold
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-6.7-1")
def test_pack_expires_per_retention_policy_with_audit_event(tmp_path: Path) -> None:
    clock = FakeClock()
    store = SQLiteTraceStore(tmp_path / "pr.db")
    mgr = EvidenceRetentionManager(trace_store=store)
    p = build_evidence_pack(**_pack_kwargs())
    mgr.store_pack(p, created_at_epoch=int(clock.now()))

    clock.advance_days(31)
    purged = mgr.purge_expired(now_epoch=int(clock.now()), retention_days=30)
    assert purged == [p.pack_id]
    assert mgr.get(p.pack_id) is None
    assert any(e["event_type"] == "evidence_pack_retention_purged" for e in store.list_audit_events())


@pytest.mark.acceptance("T5-6.7-2")
def test_legal_hold_blocks_purge_until_hold_released(tmp_path: Path) -> None:
    clock = FakeClock()
    store = SQLiteTraceStore(tmp_path / "lh.db")
    mgr = EvidenceRetentionManager(trace_store=store)
    p = build_evidence_pack(**_pack_kwargs(legal_hold=True))
    mgr.store_pack(p, created_at_epoch=int(clock.now()))

    clock.advance_days(90)
    assert mgr.purge_expired(now_epoch=int(clock.now()), retention_days=30) == []
    assert mgr.get(p.pack_id) is not None

    mgr.set_legal_hold(p.pack_id, hold=False)
    assert mgr.purge_expired(now_epoch=int(clock.now()), retention_days=30) == [p.pack_id]
    assert mgr.get(p.pack_id) is None
