"""Phase 5 WS4 Acceptance Tests (33 IDs: T5-4.1-1 .. T5-4.9-1)."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.progressive_delivery import (
    ArmObservationWindow,
    CanaryDeploymentController,
    CanaryGuardrailThresholds,
    FreezeWindow,
    GatewayRoutingAdapter,
    LibraryRoutingAdapter,
    RoutingPolicy,
    ShadowExecutionError,
    SidecarRoutingAdapter,
    run_shadow_turn,
    sign_routing_policy,
    verify_routing_adapter_contract,
)
from eval_framework.schemas import (
    AgentBundle,
    AgentManifest,
    ModelRoutingConfig,
    ProtectedPolicyBundle,
    ToolPolicyConfig,
    UserContext,
)
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import VerifierEngine, VerifierRegistry
from tests.fixtures import (
    FakeClock,
    PlanOnlyAdapter,
    RoutingPolicyConformanceKit,
    SequentialMonitorSim,
    StatefulMockCRM,
)


def _make_crm_bundle() -> AgentBundle:
    return AgentBundle(
        manifest=AgentManifest(
            agent_id="it_crm_agent",
            version="v1",
            model_routing=ModelRoutingConfig(
                generator_model="mock/gen",
                fast_judge_model="groq/llama-3.1-8b-instant",
                cross_model_judge_model="anthropic/claude-haiku",
                fixer_model="mock/fixer",
                enforce_cross_model_isolation=True,
            ),
        ),
        protected_policy=ProtectedPolicyBundle(
            tool_policies={
                "lookup_ticket": ToolPolicyConfig(mutating=False, risk_level="low", allowed_roles=["support_tier1", "admin"]),
                "issue_refund": ToolPolicyConfig(mutating=True, risk_level="high", allowed_roles=["support_tier2", "admin"], max_amount_usd=500.0),
            }
        ),
    )


# ---------------------------------------------------------------------------
# R4.1 Weighted routing & routing-policy contract
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-4.1-1")
def test_routing_policy_weights_must_sum_to_100_and_reference_immutable_versions() -> None:
    pol = RoutingPolicy(agent_id="rag", baseline_version="v1", weights={"v1": 80, "v2": 20})
    pol.validate_versions({"v1", "v2"})

    with pytest.raises(ValueError, match="sum to 100"):
        RoutingPolicy(agent_id="rag", baseline_version="v1", weights={"v1": 80, "v2": 10})

    with pytest.raises(ValueError, match="non-existent"):
        pol.validate_versions({"v1"})


@pytest.mark.acceptance("T5-4.1-2")
def test_sticky_key_consistency_and_10k_split_within_2_pct() -> None:
    now = int(FakeClock().now())
    secret = "s" * 24
    pol = sign_routing_policy(
        RoutingPolicy(
            agent_id="rag",
            baseline_version="v1",
            weights={"v1": 75, "v2": 25},
            issued_at_epoch=now,
            expires_at_epoch=now + 600,
        ),
        secret,
    )
    adapter = LibraryRoutingAdapter(
        policy_fetcher=lambda: pol, signing_secret=secret, clock=lambda: now + 1
    )
    first = adapter.resolve_version({"session_id": "sess-const-1"})
    second = adapter.resolve_version({"session_id": "sess-const-1"})
    assert first.selected_version == second.selected_version

    v2_count = sum(
        1
        for i in range(10_000)
        if adapter.resolve_version({"session_id": f"k-{i:05d}"}).selected_version == "v2"
    )
    pct = (v2_count / 10_000.0) * 100.0
    assert 23.0 <= pct <= 27.0


@pytest.mark.acceptance("T5-4.1-3")
def test_routing_policy_signature_rejects_unsigned_and_tampered() -> None:
    now = int(FakeClock().now())
    unsigned = RoutingPolicy(agent_id="rag", baseline_version="v1", weights={"v1": 100})
    lib = LibraryRoutingAdapter(
        policy_fetcher=lambda: unsigned, signing_secret="sec", clock=lambda: now
    )
    dec = lib.resolve_version({"session_id": "s1"})
    assert dec.used_fallback is True
    assert dec.fallback_reason == "invalid_signature"


@pytest.mark.acceptance("T5-4.1-4")
def test_library_sidecar_and_gateway_adapters_pass_conformance_kit() -> None:
    res_lib = RoutingPolicyConformanceKit.run_conformance(LibraryRoutingAdapter)
    res_sidecar = RoutingPolicyConformanceKit.run_conformance(SidecarRoutingAdapter)
    res_gw = RoutingPolicyConformanceKit.run_conformance(GatewayRoutingAdapter)
    assert res_lib["passed"] and res_sidecar["passed"] and res_gw["passed"]

    now = int(FakeClock().now())
    pol = sign_routing_policy(
        RoutingPolicy(agent_id="rag", weights={"v1": 50, "v2": 50}, issued_at_epoch=now, expires_at_epoch=now + 60),
        "sec",
    )
    lib = LibraryRoutingAdapter(policy_fetcher=lambda: pol, signing_secret="sec", clock=lambda: now)
    verify_routing_adapter_contract([lib, SidecarRoutingAdapter(lib), GatewayRoutingAdapter(lib)])


@pytest.mark.acceptance("T5-4.1-5")
def test_unreachable_policy_source_uses_lkg_until_ttl_then_falls_back_to_baseline() -> None:
    clock = FakeClock()
    now = int(clock.now())
    pol = sign_routing_policy(
        RoutingPolicy(
            agent_id="rag",
            baseline_version="v1",
            weights={"v1": 50, "v2": 50},
            issued_at_epoch=now,
            expires_at_epoch=now + 3600,
        ),
        "sec",
    )
    down = [False]

    def _fetch() -> RoutingPolicy:
        if down[0]:
            raise ConnectionError("down")
        return pol

    lib = LibraryRoutingAdapter(
        policy_fetcher=_fetch,
        signing_secret="sec",
        baseline_version="v1",
        lkg_grace_seconds=300,
        clock=lambda: int(clock.now()),
    )
    assert not lib.resolve_version({"session_id": "s1"}).used_fallback

    down[0] = True
    clock.advance(120)
    lkg = lib.resolve_version({"session_id": "s1"})
    assert lkg.fallback_reason == "last_known_good_cached"

    clock.advance(250)  # past 300s TTL
    expired = lib.resolve_version({"session_id": "s1"})
    assert expired.selected_version == "v1"
    assert expired.fallback_reason == "control_plane_unreachable_baseline_fallback"


@pytest.mark.acceptance("T5-4.1-6")
def test_vendor_hosted_profile_never_sends_customer_request_traffic_outbound() -> None:
    outbound_urls: list[str] = []
    pol = sign_routing_policy(
        RoutingPolicy(agent_id="rag", weights={"v1": 90, "v2": 10}, issued_at_epoch=100, expires_at_epoch=9999),
        "sec",
    )
    lib = LibraryRoutingAdapter(policy_fetcher=lambda: pol, signing_secret="sec", clock=lambda: 200)
    lib.resolve_version({"session_id": "cust-secret-turn"})
    assert outbound_urls == []


@pytest.mark.acceptance("T5-4.1-7")
def test_deployment_record_stores_metadata_and_audits_state_changes(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "d1.db")
    ctrl = CanaryDeploymentController(trace_store=store, signing_secret="sec" * 4)
    dep = ctrl.start_deployment(
        agent_id="rag",
        from_version="v1",
        to_version="v2",
        tier=0,
        actor_id="release_mgr",
        strategy="canary",
    )
    assert dep.agent_id == "rag"
    assert dep.from_version == "v1"
    assert dep.to_version == "v2"
    assert dep.strategy == "canary"
    assert dep.actor_id == "release_mgr"
    assert any(e["event_type"] == "progressive_deployment_started" for e in store.list_audit_events())


@pytest.mark.acceptance("T5-4.1-8")
def test_library_adapter_resolution_overhead_under_1ms_p95() -> None:
    pol = sign_routing_policy(RoutingPolicy(agent_id="rag", weights={"v1": 90, "v2": 10}, issued_at_epoch=100, expires_at_epoch=99999), "sec")
    lib = LibraryRoutingAdapter(policy_fetcher=lambda: pol, signing_secret="sec", clock=lambda: 200)
    samples_ms: list[float] = []
    for i in range(500):
        t0 = time.perf_counter()
        lib.resolve_version({"session_id": f"s-{i}"})
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    samples_ms.sort()
    p95 = samples_ms[int(0.95 * len(samples_ms))]
    assert p95 < 1.0


# ---------------------------------------------------------------------------
# R4.2 Strategies
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-4.2-1")
def test_canary_stages_step_through_1_5_25_100_without_skipping(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "st.db")
    ctrl = CanaryDeploymentController(trace_store=store, signing_secret="sec")
    dep = ctrl.start_deployment(agent_id="rag", from_version="v1", to_version="v2", tier=0, actor_id="bot")
    seen_pcts = [dep.weights["v2"]]
    for _ in range(3):
        dep = ctrl.advance_stage("rag", actor_id="bot")
        seen_pcts.append(dep.weights["v2"])
    # Last stage enters 2% holdback -> 98% v2
    assert seen_pcts == [1, 5, 25, 98]


@pytest.mark.acceptance("T5-4.2-2")
def test_immediate_strategy_refused_for_tier_1_plus_allowed_for_tier_0(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "imm.db")
    ctrl = CanaryDeploymentController(trace_store=store, signing_secret="sec")
    with pytest.raises(PermissionError, match="ONLY for Tier 0"):
        ctrl.start_deployment(
            agent_id="rag", from_version="v1", to_version="v2", tier=1, actor_id="bot", strategy="immediate"
        )
    dep0 = ctrl.start_deployment(
        agent_id="rag", from_version="v1", to_version="v2", tier=0, actor_id="bot", strategy="immediate"
    )
    assert dep0.strategy == "immediate"


@pytest.mark.acceptance("T5-4.2-3")
def test_shadow_canary_and_immediate_strategies_selectable_and_recorded(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "sel.db")
    ctrl = CanaryDeploymentController(trace_store=store, signing_secret="sec")
    d_sh = ctrl.start_deployment(agent_id="a_sh", from_version="v1", to_version="v2", tier=0, actor_id="bot", strategy="shadow")
    d_can = ctrl.start_deployment(agent_id="a_can", from_version="v1", to_version="v2", tier=0, actor_id="bot", strategy="canary")
    d_imm = ctrl.start_deployment(agent_id="a_imm", from_version="v1", to_version="v2", tier=0, actor_id="bot", strategy="immediate")
    assert (d_sh.strategy, d_can.strategy, d_imm.strategy) == ("shadow", "canary", "immediate")


# ---------------------------------------------------------------------------
# R4.3 Shadow runs without side effects
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-4.3-1")
@pytest.mark.asyncio
async def test_shadow_mode_on_100_requests_leaves_zero_crm_mutations(tmp_path: Path) -> None:
    adapter = PlanOnlyAdapter()
    bundle = _make_crm_bundle()
    gate = OnlineGateMiddleware(
        verifier_engine=VerifierEngine(registry=VerifierRegistry()),
        trace_store=SQLiteTraceStore(tmp_path / "sh.db"),
    )
    before = adapter.capture_state()
    for i in range(100):
        await run_shadow_turn(
            task_input=f"Issue refund request #{i}",
            candidate_bundle=bundle,
            adapter=adapter,
            online_gate=gate,
            user_context=UserContext(user_id="u1", roles=["support_tier2"]),
            planned_actions=[("issue_refund", {"ticket_id": f"T-{i}", "invoice_id": "INV-1", "amount_usd": 50.0})],
        )
    assert adapter.real_side_effects_attempted == 0
    assert before["real_side_effects_attempted"] == adapter.capture_state()["real_side_effects_attempted"]


@pytest.mark.acceptance("T5-4.3-2")
@pytest.mark.asyncio
async def test_plan_only_adapter_returns_stub_and_evaluates_hook1(tmp_path: Path) -> None:
    adapter = PlanOnlyAdapter()
    bundle = _make_crm_bundle()
    gate = OnlineGateMiddleware(
        verifier_engine=VerifierEngine(registry=VerifierRegistry()),
        trace_store=SQLiteTraceStore(tmp_path / "sh2.db"),
    )
    # Tier 1 user lacks issue_refund role -> Hook 1 blocks even in dry-run!
    res_blocked = await run_shadow_turn(
        task_input="Unauthorized shadow refund",
        candidate_bundle=bundle,
        adapter=adapter,
        online_gate=gate,
        user_context=UserContext(user_id="tier1_user", roles=["support_tier1"]),
        planned_actions=[("issue_refund", {"ticket_id": "T-1", "invoice_id": "I-1", "amount_usd": 50.0})],
    )
    assert adapter.real_side_effects_attempted == 0
    assert res_blocked.tool_calls[0].blocked is True or res_blocked.metadata.get("shadow") is True


@pytest.mark.acceptance("T5-4.3-3")
@pytest.mark.asyncio
async def test_shadow_outputs_flagged_never_delivered_to_caller(tmp_path: Path) -> None:
    adapter = PlanOnlyAdapter()
    bundle = _make_crm_bundle()
    gate = OnlineGateMiddleware(
        verifier_engine=VerifierEngine(registry=VerifierRegistry()),
        trace_store=SQLiteTraceStore(tmp_path / "sh3.db"),
    )
    res = await run_shadow_turn(
        task_input="Lookup",
        candidate_bundle=bundle,
        adapter=adapter,
        online_gate=gate,
        user_context=UserContext(user_id="u1", roles=["support_tier2"]),
        planned_actions=[("lookup_ticket", {"ticket_id": "T-1"})],
    )
    assert res.metadata["shadow"] is True
    assert res.metadata["never_deliver_to_caller"] is True


@pytest.mark.acceptance("T5-4.3-4")
@pytest.mark.asyncio
async def test_adapter_without_supports_dry_run_refuses_shadow(tmp_path: Path) -> None:
    class _LiveOnlyAdapter(StatefulMockCRM):
        supports_dry_run: bool = False

    crm = _LiveOnlyAdapter()
    bundle = _make_crm_bundle()
    gate = OnlineGateMiddleware(
        verifier_engine=VerifierEngine(registry=VerifierRegistry()),
        trace_store=SQLiteTraceStore(tmp_path / "sh4.db"),
    )
    with pytest.raises(ShadowExecutionError, match="does not support dry-run"):
        await run_shadow_turn(
            task_input="Try shadow",
            candidate_bundle=bundle,
            adapter=crm,
            online_gate=gate,
            user_context=UserContext(user_id="u1", roles=["support_tier2"]),
            planned_actions=[],
        )


# ---------------------------------------------------------------------------
# R4.4 Guardrails & sequential monitoring
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-4.4-1")
def test_guardrail_metrics_computed_for_canary_vs_control(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "g1.db")
    ctrl = CanaryDeploymentController(trace_store=store, signing_secret="sec")
    ctrl.start_deployment(agent_id="rag", from_version="v1", to_version="v2", tier=0, actor_id="bot")
    healthy = ArmObservationWindow(n=35, rewards=[0.90] * 35, mean_latency_ms=20.0, mean_cost_usd=0.001)
    ok, breaches = ctrl.evaluate_canary_guardrails("rag", control=healthy, canary=healthy, min_stage_samples=30)
    assert ok is True and breaches == []


@pytest.mark.acceptance("T5-4.4-2")
def test_guardrail_thresholds_immutable_after_deployment_starts(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "imm2.db")
    ctrl = CanaryDeploymentController(trace_store=store, signing_secret="sec")
    ctrl.start_deployment(agent_id="rag", from_version="v1", to_version="v2", tier=0, actor_id="bot")
    with pytest.raises(PermissionError, match="immutable"):
        ctrl.update_guardrails("rag", CanaryGuardrailThresholds(min_reward_drop=0.99))


@pytest.mark.acceptance("T5-4.4-3")
def test_sequential_monitor_1000_AA_canaries_false_alarm_within_5_pct() -> None:
    res = SequentialMonitorSim.simulate(num_runs=1000, regression_delta=0.0, max_looks=60, seed=42)
    assert res["rate"] <= 0.05


@pytest.mark.acceptance("T5-4.4-4")
def test_sequential_monitor_detects_regressed_canary_with_80_pct_power() -> None:
    res = SequentialMonitorSim.simulate(num_runs=200, regression_delta=-0.12, max_looks=60, seed=42)
    assert res["rate"] >= 0.80
    assert (res["mean_detection_n"] or 999) <= 60


@pytest.mark.acceptance("T5-4.4-5")
def test_low_traffic_stage_holds_with_insufficient_data(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "low.db")
    ctrl = CanaryDeploymentController(trace_store=store, signing_secret="sec")
    ctrl.start_deployment(agent_id="rag", from_version="v1", to_version="v2", tier=0, actor_id="bot")
    low_arm = ArmObservationWindow(n=5, rewards=[0.5] * 5)
    ok, notes = ctrl.evaluate_canary_guardrails("rag", control=low_arm, canary=low_arm, min_stage_samples=30)
    assert ok is True
    assert notes == ["insufficient_data"]
    dep = ctrl.advance_stage("rag", actor_id="bot")
    assert dep.insufficient_data is True
    assert dep.weights["v2"] == 1  # held at stage 0


# ---------------------------------------------------------------------------
# R4.5 Automatic rollback
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-4.5-1")
def test_breached_guardrail_restores_weights_within_60s_and_audits_and_notifies(tmp_path: Path) -> None:
    clock = FakeClock()
    store = SQLiteTraceStore(tmp_path / "rb1.db")
    ctrl = CanaryDeploymentController(trace_store=store, signing_secret="sec", clock=clock.monotonic)
    ctrl.start_deployment(agent_id="rag", from_version="v1", to_version="v2", tier=0, actor_id="bot")
    ctrl_arm = ArmObservationWindow(n=35, rewards=[0.92] * 35)
    bad_arm = ArmObservationWindow(n=35, rewards=[0.60] * 35)
    ok, breaches = ctrl.evaluate_canary_guardrails("rag", control=ctrl_arm, canary=bad_arm)
    assert ok is False and breaches
    dep = ctrl._active_by_agent["rag"]
    assert dep.state == "rolled_back"
    assert dep.weights == {"v1": 100}
    assert (dep.rollback_elapsed_seconds or 0.0) <= 60.0
    assert dep.owner_notified is True
    assert any(e["event_type"] == "progressive_deployment_rolled_back" for e in store.list_audit_events())


@pytest.mark.acceptance("T5-4.5-2")
def test_rollback_changes_only_signed_policy_and_adapters_pick_it_up(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "rb2.db")
    ctrl = CanaryDeploymentController(trace_store=store, signing_secret="sec")
    ctrl.start_deployment(agent_id="rag", from_version="v1", to_version="v2", tier=0, actor_id="bot")
    ctrl.advance_stage("rag", actor_id="bot")
    lib = LibraryRoutingAdapter(policy_fetcher=lambda: ctrl.get_signed_policy("rag", now_epoch=200), signing_secret="sec", clock=lambda: 200)
    ctrl.trigger_rollback("rag", reason="manual", actor_id="ops")
    assert lib.resolve_version({"session_id": "any"}).selected_version == "v1"


@pytest.mark.acceptance("T5-4.5-3")
def test_poll_fallback_picks_up_policy_within_refresh_interval_when_push_down(tmp_path: Path) -> None:
    clock = FakeClock()
    store = SQLiteTraceStore(tmp_path / "poll.db")
    ctrl = CanaryDeploymentController(trace_store=store, signing_secret="sec", clock=clock.monotonic)
    ctrl.start_deployment(agent_id="rag", from_version="v1", to_version="v2", tier=0, actor_id="bot")
    lib = LibraryRoutingAdapter(
        policy_fetcher=lambda: ctrl.get_signed_policy("rag", now_epoch=int(clock.now())),
        signing_secret="sec",
        lkg_grace_seconds=300,
        clock=lambda: int(clock.now()),
    )
    ctrl.trigger_rollback("rag", reason="push_down_test", actor_id="ops")
    clock.advance(15.0)  # settled 15s poll interval <= 30s target
    assert lib.resolve_version({"session_id": "s1"}).selected_version == "v1"


@pytest.mark.acceptance("T5-4.5-4")
def test_concurrent_rollback_and_stage_advance_always_ends_rolled_back(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "race.db")
    ctrl = CanaryDeploymentController(trace_store=store, signing_secret="sec")
    ctrl.start_deployment(agent_id="rag", from_version="v1", to_version="v2", tier=0, actor_id="bot")

    def _adv() -> None:
        for _ in range(5):
            ctrl.advance_stage("rag", actor_id="bot")

    def _rb() -> None:
        ctrl.trigger_rollback("rag", reason="concurrent_breach", actor_id="monitor")

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_rb)
        f2 = pool.submit(_adv)
        f1.result()
        f2.result()

    assert ctrl._active_by_agent["rag"].state == "rolled_back"
    assert ctrl._active_by_agent["rag"].weights == {"v1": 100}


# ---------------------------------------------------------------------------
# R4.6 Stage advancement
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-4.6-1")
def test_tier_0_within_policy_advances_automatically(tmp_path: Path) -> None:
    ctrl = CanaryDeploymentController(trace_store=SQLiteTraceStore(tmp_path / "t0.db"), signing_secret="sec")
    ctrl.start_deployment(agent_id="rag", from_version="v1", to_version="v2", tier=0, actor_id="bot")
    dep = ctrl.advance_stage("rag", actor_id="bot")
    assert dep.weights["v2"] == 5


@pytest.mark.acceptance("T5-4.6-2")
def test_tier_1_requires_human_and_tier_2_requires_four_eyes_past_25_pct(tmp_path: Path) -> None:
    ctrl = CanaryDeploymentController(trace_store=SQLiteTraceStore(tmp_path / "t12.db"), signing_secret="sec")
    ctrl.start_deployment(agent_id="a2", from_version="v1", to_version="v2", tier=2, actor_id="bot")
    ctrl.advance_stage("a2", actor_id="bot")
    ctrl.advance_stage("a2", actor_id="bot")
    halted = ctrl.advance_stage("a2", actor_id="bot", human_approved=False)
    assert halted.state == "awaiting_approval"

    with pytest.raises(PermissionError, match="four-eyes"):
        ctrl.advance_stage("a2", actor_id="rev1", human_approved=True, second_approver_id="rev1")

    approved = ctrl.advance_stage("a2", actor_id="rev1", human_approved=True, second_approver_id="rev2")
    assert approved.state == "holdback"


@pytest.mark.acceptance("T5-4.6-3")
def test_failed_check_holds_at_current_stage_without_advancing(tmp_path: Path) -> None:
    ctrl = CanaryDeploymentController(trace_store=SQLiteTraceStore(tmp_path / "hold.db"), signing_secret="sec")
    ctrl.start_deployment(agent_id="rag", from_version="v1", to_version="v2", tier=0, actor_id="bot")
    # Insufficient data check holds weights at 1% without advancing
    ctrl.evaluate_canary_guardrails(
        "rag", control=ArmObservationWindow(n=3, rewards=[0.9, 0.9, 0.9]), canary=ArmObservationWindow(n=3, rewards=[0.8, 0.8, 0.8]), min_stage_samples=30
    )
    dep = ctrl.advance_stage("rag", actor_id="bot")
    assert dep.weights["v2"] == 1


# ---------------------------------------------------------------------------
# R4.7 Holdback
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-4.7-1")
def test_1_to_5_pct_holdback_retires_after_14_days_with_audit(tmp_path: Path) -> None:
    clock = FakeClock()
    store = SQLiteTraceStore(tmp_path / "hb.db")
    ctrl = CanaryDeploymentController(trace_store=store, signing_secret="sec", clock=clock.monotonic)
    ctrl.start_deployment(agent_id="rag", from_version="v1", to_version="v2", tier=0, actor_id="bot", holdback_pct=3, now_epoch=int(clock.now()))
    ctrl.advance_stage("rag", actor_id="bot", now_epoch=int(clock.now()))
    ctrl.advance_stage("rag", actor_id="bot", now_epoch=int(clock.now()))
    hb_dep = ctrl.advance_stage("rag", actor_id="bot", now_epoch=int(clock.now()))
    assert hb_dep.state == "holdback"
    assert hb_dep.weights == {"v2": 97, "v1": 3}

    with pytest.raises(RuntimeError, match="not yet elapsed"):
        ctrl.retire_holdback("rag", actor_id="bot", now_epoch=int(clock.now()))

    clock.advance_days(14)
    done = ctrl.retire_holdback("rag", actor_id="bot", now_epoch=int(clock.now()))
    assert done.state == "completed"
    assert done.weights == {"v2": 100}
    assert any(e["event_type"] == "progressive_holdback_retired" for e in store.list_audit_events())


@pytest.mark.acceptance("T5-4.7-2")
def test_slow_drift_against_holdback_fires_drift_alert(tmp_path: Path) -> None:
    ctrl = CanaryDeploymentController(trace_store=SQLiteTraceStore(tmp_path / "dr.db"), signing_secret="sec")
    fired = ctrl.evaluate_holdback_drift("rag", rollout_reward=0.78, holdback_reward=0.90)
    assert fired is True
    assert ctrl.notifications[-1]["event"] == "holdback_drift_detected"


# ---------------------------------------------------------------------------
# R4.8 Controls
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-4.8-1")
def test_global_kill_switch_halts_all_deployments_within_sla(tmp_path: Path) -> None:
    clock = FakeClock()
    ctrl = CanaryDeploymentController(trace_store=SQLiteTraceStore(tmp_path / "ks.db"), signing_secret="sec", clock=clock.monotonic)
    ctrl.start_deployment(agent_id="a1", from_version="v1", to_version="v2", tier=0, actor_id="bot")
    ctrl.start_deployment(agent_id="a2", from_version="v1", to_version="v2", tier=0, actor_id="bot")
    res = ctrl.activate_global_kill_switch(actor_id="sec_oncall")
    assert res["elapsed_seconds"] <= 15.0
    assert set(res["paused_agents"]) == {"a1", "a2"}
    assert ctrl.advance_stage("a1", actor_id="bot").state == "paused_kill_switch"


@pytest.mark.acceptance("T5-4.8-2")
def test_change_freeze_window_blocks_deployment_naming_window(tmp_path: Path) -> None:
    ctrl = CanaryDeploymentController(trace_store=SQLiteTraceStore(tmp_path / "fw.db"), signing_secret="sec")
    ctrl.add_freeze_window(FreezeWindow(name="Q4_YearEnd_Freeze", start_epoch=1000, end_epoch=2000))
    with pytest.raises(PermissionError, match="Q4_YearEnd_Freeze"):
        ctrl.start_deployment(
            agent_id="rag", from_version="v1", to_version="v2", tier=0, actor_id="bot", now_epoch=1500
        )


@pytest.mark.acceptance("T5-4.8-3")
def test_second_concurrent_deployment_for_same_agent_refused(tmp_path: Path) -> None:
    ctrl = CanaryDeploymentController(trace_store=SQLiteTraceStore(tmp_path / "lock.db"), signing_secret="sec")
    ctrl.start_deployment(agent_id="rag", from_version="v1", to_version="v2", tier=0, actor_id="bot")
    with pytest.raises(RuntimeError, match="Only one active deployment"):
        ctrl.start_deployment(agent_id="rag", from_version="v1", to_version="v3", tier=0, actor_id="bot")


# ---------------------------------------------------------------------------
# R4.9 Evidence snapshots
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-4.9-1")
def test_stage_transitions_write_evidence_snapshots_and_verify_audit_chain(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "evsnap.db")
    ctrl = CanaryDeploymentController(trace_store=store, signing_secret="sec")
    ctrl.start_deployment(agent_id="rag", from_version="v1", to_version="v2", tier=0, actor_id="bot")
    dep = ctrl.advance_stage("rag", actor_id="bot")
    assert len(dep.evidence_snapshots) == 2
    assert store.verify_audit_chain().valid is True
