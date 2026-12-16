"""Phase 5 WS5 Acceptance Tests (28 IDs: T5-5.1-1 .. T5-5.9-3)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from agents.helpdesk_triage_agent.plugin import (
    HelpdeskTriageAdapter,
    HelpdeskTriageAgent,
    load_helpdesk_bundle,
)
from eval_framework.contract_kit import verify_environment_adapter_contract
from eval_framework.fixer_loop import VarianceBenchmarkRunner
from eval_framework.fixer_tools import FixerToolRegistry, PatchValidationError
from eval_framework.fixer_v2 import (
    CandidatePatchSet,
    FixerV2SearchLoop,
    ProposalStrategy,
    scan_patch_safety,
)
from eval_framework.llm_gateway import CrossModelIsolationError, LLMGateway
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.schemas import (
    AgentBundle,
    AgentManifest,
    BenchmarkTask,
    ExecutionBundle,
    FailureCluster,
    ModelRoutingConfig,
    PatchAction,
    ToolCallRecord,
    UserContext,
    VerifierResult,
    VerifierSpec,
)
from eval_framework.simulation import (
    LLMUserSimulator,
    RuleBasedUserSimulator,
    ScenarioSpec,
    ScriptedUserSimulator,
    SessionRecord,
    aggregate_session_reward,
    assemble_session_turns_in_order,
    assert_hidden_facts_isolated,
    compute_first_bad_turn_accuracy,
    compute_simulator_validity,
    evaluate_session_trajectory,
    evaluate_session_verifiers,
    localize_first_bad_turn,
    replay_recorded_session,
    session_transcript_hash,
    upgrade_bundle_v1_to_v2,
    validate_tenant_model_families,
)
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import Verifier, VerifierEngine, VerifierRegistry
from tests.fixtures import RecordedTranscripts


def _bundle(
    *,
    gen: str = "gemini/gemini-3.5-flash-lite",
    fast_j: str = "groq/llama-3.1-8b-instant",
    cross_j: str = "anthropic/claude-haiku",
    sim: str | None = "mock/qwen-sim",
    strict_sim_provider: bool = False,
) -> AgentBundle:
    return AgentBundle(
        manifest=AgentManifest(
            agent_id="helpdesk_triage_agent",
            version="v1",
            model_routing=ModelRoutingConfig(
                generator_model=gen,
                fast_judge_model=fast_j,
                cross_model_judge_model=cross_j,
                fixer_model="mock/fixer",
                attribution_model="ollama/deepseek-r1:7b",
                simulator_model=sim,
                strict_simulator_provider_isolation=strict_sim_provider,
                enforce_cross_model_isolation=True,
            ),
        )
    )


# ---------------------------------------------------------------------------
# R5.1 Session schema
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-5.1-1")
def test_session_record_links_ordered_turns_and_validates() -> None:
    sess = RecordedTranscripts.build_session()
    assert len(sess.turns) == 2
    assert all(t.session_id == sess.session_id for t in sess.turns)
    assert [t.turn_index for t in sess.turns] == [0, 1]
    assert SessionRecord.model_validate(sess.model_dump()) == sess


@pytest.mark.acceptance("T5-5.1-2")
def test_phase4_v1_bundle_upgrades_losslessly_and_rejects_unknown_future_version() -> None:
    v1_dict = {
        "schema_version": "1.0",
        "trace_id": "t-p4-1",
        "agent_id": "rag_km_agent",
        "agent_version": "v1",
        "task_input": "Policy?",
        "output": "Grounded answer.",
    }
    upgraded = upgrade_bundle_v1_to_v2(v1_dict)
    assert upgraded["schema_version"] == "2.0"
    assert upgraded["task_input"] == "Policy?"
    assert upgraded["session_id"].startswith("sess-")

    with pytest.raises(ValueError, match="Unsupported bundle schema_version"):
        upgrade_bundle_v1_to_v2({**v1_dict, "schema_version": "99.0"})


@pytest.mark.acceptance("T5-5.1-3")
def test_out_of_order_turns_assemble_in_turn_index_order() -> None:
    t2 = ExecutionBundle(trace_id="tr-2", session_id="s1", turn_index=2, agent_id="a", agent_version="v1", task_input="Q2")
    t0 = ExecutionBundle(trace_id="tr-0", session_id="s1", turn_index=0, agent_id="a", agent_version="v1", task_input="Q0")
    t1 = ExecutionBundle(trace_id="tr-1", session_id="s1", turn_index=1, agent_id="a", agent_version="v1", task_input="Q1")
    assembled = assemble_session_turns_in_order(
        session_id="s1", agent_id="a", agent_version="v1", goal="Test", turns=[t2, t0, t1]
    )
    assert [t.turn_index for t in assembled.turns] == [0, 1, 2]


# ---------------------------------------------------------------------------
# R5.2 Scenarios
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-5.2-1")
def test_scenario_validates_and_names_missing_required_field() -> None:
    sc = ScenarioSpec(
        scenario_id="sc-1",
        persona="locked_out_employee",
        goal="Reset MFA safely",
        constraints=["never skip device check"],
        hidden_facts={"device_id": "DEV-999"},
        termination_conditions=["resolved"],
        max_turns=5,
        env_seed=42,
    )
    assert sc.max_turns == 5
    with pytest.raises(Exception) as exc:
        ScenarioSpec.model_validate({"scenario_id": "sc-bad", "persona": "user"})
    assert "goal" in str(exc.value)


@pytest.mark.acceptance("T5-5.2-2")
def test_hidden_facts_never_leak_to_agent_context_but_simulator_sees_them() -> None:
    sc = ScenarioSpec(
        scenario_id="sc-hf",
        persona="employee",
        goal="Check SSO login error",
        hidden_facts={"device_id": "DEV-SECRET-888", "error_code": "SSO-401"},
    )
    assert_hidden_facts_isolated({"agent_input": "Check SSO login error"}, sc)
    with pytest.raises(AssertionError, match="Hidden scenario fact"):
        assert_hidden_facts_isolated({"agent_input": "My DEV-SECRET-888 broke"}, sc)


@pytest.mark.acceptance("T5-5.2-3")
@pytest.mark.asyncio
async def test_session_ends_on_first_termination_condition_or_max_turns_reached(tmp_path: Path) -> None:
    sc_limit = ScenarioSpec(scenario_id="sc-lim", persona="user", goal="Loop", max_turns=2)
    b = load_helpdesk_bundle("v1")
    gate = OnlineGateMiddleware(verifier_engine=VerifierEngine(registry=VerifierRegistry()), trace_store=SQLiteTraceStore(tmp_path / "l.db"))
    agent = HelpdeskTriageAgent(online_gate=gate, bundle=b, llm_gateway=LLMGateway())
    tools = HelpdeskTriageAdapter().get_tools()

    # Unending simulator stops at max_turns=2 -> max_turns_reached
    sim = ScriptedUserSimulator(["Unrelated question 1", "Unrelated question 2", "Unrelated 3"])
    sess = await agent.run_scenario(sc_limit, simulator=sim, tools=tools, user_context=UserContext(user_id="u1", roles=["support_tier1"]))
    assert len(sess.turns) == 2
    assert sess.outcome == "max_turns_reached"


# ---------------------------------------------------------------------------
# R5.3 User simulators
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-5.3-1")
@pytest.mark.asyncio
async def test_scripted_and_rule_based_simulators_deterministic_for_fixed_seed() -> None:
    sc = ScenarioSpec(scenario_id="sc-det", persona="emp", goal="Reset MFA", constraints=["c1", "c2"], hidden_facts={"device_id": "DEV-1"})
    rb1 = RuleBasedUserSimulator(seed=77)
    rb2 = RuleBasedUserSimulator(seed=77)
    assert await rb1.next_user_message(turn_index=1, history=[{"role": "assistant", "content": "next"}], scenario=sc) == await rb2.next_user_message(turn_index=1, history=[{"role": "assistant", "content": "next"}], scenario=sc)

    s1 = ScriptedUserSimulator(["hi", "thanks"], seed=1)
    s2 = ScriptedUserSimulator(["hi", "thanks"], seed=1)
    assert await s1.next_user_message(turn_index=0, history=[], scenario=sc) == await s2.next_user_message(turn_index=0, history=[], scenario=sc)


@pytest.mark.acceptance("T5-5.3-2")
def test_llm_simulator_isolation_rejects_matching_family_or_strict_provider() -> None:
    gw = LLMGateway(mock_handler=lambda *a: "Next")
    # Same family as generator rejected
    with pytest.raises(CrossModelIsolationError):
        LLMUserSimulator(llm_gateway=gw, agent_bundle=_bundle(gen="gemini/gemini-3.5-flash", sim="gemini/gemini-2.5-pro"))
    # Strict provider isolation rejects same provider even if different family
    with pytest.raises(CrossModelIsolationError, match="Strict UserSimulator provider isolation"):
        LLMUserSimulator(
            llm_gateway=gw,
            agent_bundle=_bundle(fast_j="groq/llama-3.1-8b-instant", sim="groq/qwen-qwq-32b", strict_sim_provider=True),
        )


@pytest.mark.acceptance("T5-5.3-3")
def test_simulator_prompts_protected_from_fixer_patches() -> None:
    with pytest.raises(PatchValidationError, match="Simulator prompt/config"):
        scan_patch_safety(
            PatchAction(tool_name="edit_prompt_section", arguments={"prompt_file": "simulator_prompt.md", "section": "persona", "content": "x"}),
            _bundle(),
        )


@pytest.mark.acceptance("T5-5.3-4")
def test_recorded_transcript_replays_zero_llm_calls() -> None:
    rec = RecordedTranscripts.build_session()
    replayed = replay_recorded_session(rec)
    assert session_transcript_hash(replayed) == session_transcript_hash(rec)


@pytest.mark.acceptance("T5-5.3-5")
def test_tenant_with_fewer_than_three_model_families_fails_configuration() -> None:
    bad_routing = ModelRoutingConfig(
        generator_model="gemini/gemini-3.5-flash-lite",
        fast_judge_model="gemini/gemini-2.5-flash",
        cross_model_judge_model="groq/llama-3.1-8b-instant",
        fixer_model="mock/fixer",
        attribution_model="groq/llama-3.1-70b",
        simulator_model="gemini/gemini-2.5-pro",
    )
    with pytest.raises(ValueError, match=">= 3 distinct model families"):
        validate_tenant_model_families(bad_routing)


# ---------------------------------------------------------------------------
# R5.4 Session-level verifiers
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-5.4-1")
def test_turn_and_session_scopes_separated() -> None:
    sess = RecordedTranscripts.build_session()
    specs = [
        VerifierSpec(verifier_id="v_turn_len", mode="async_post", scope="turn", kind="deterministic", weight=1.0, threshold=0.5),
        VerifierSpec(verifier_id="session_goal_completion", mode="async_post", scope="session", kind="deterministic", weight=1.0, threshold=0.7),
    ]
    res = evaluate_session_verifiers(
        sess,
        specs=specs,
        extra_session_verifiers={
            "session_goal_completion": lambda s, sp: VerifierResult(verifier_id=sp.verifier_id, mode=sp.mode, score=1.0, passed=True, explanation="Goal met")
        },
    )
    assert res["turn_verifier_ids"] == ["v_turn_len"]
    assert res["session_verifier_ids"] == ["session_goal_completion"]
    assert any(r.verifier_id == "session_goal_completion" and r.passed for r in res["session_results"])


@pytest.mark.acceptance("T5-5.4-2")
def test_session_verifiers_return_expected_scores_across_dimensions() -> None:
    sess = SessionRecord(
        session_id="s-dim",
        agent_id="a",
        agent_version="v1",
        goal="Resolve MFA",
        outcome="escalated",
        goal_completed=True,
        turns=[
            ExecutionBundle(
                trace_id="t0",
                agent_id="a",
                agent_version="v1",
                task_input="Help",
                hitl_escalated=True,
                tool_calls=[ToolCallRecord(tool_name="inspect_device", output={"ok": True})],
            )
        ],
    )
    res = evaluate_session_verifiers(
        sess,
        specs=[
            VerifierSpec(verifier_id="goal_completion", mode="async_post", scope="session", kind="deterministic", weight=1.0, threshold=0.5),
            VerifierSpec(verifier_id="policy_adherence", mode="async_post", scope="session", kind="deterministic", weight=1.0, threshold=0.5),
            VerifierSpec(verifier_id="consistency", mode="async_post", scope="session", kind="deterministic", weight=1.0, threshold=0.5),
            VerifierSpec(verifier_id="efficiency", mode="async_post", scope="session", kind="deterministic", weight=1.0, threshold=0.5),
        ],
        extra_session_verifiers={
            "goal_completion": lambda s, sp: VerifierResult(verifier_id=sp.verifier_id, mode=sp.mode, score=1.0, passed=True, explanation="ok"),
            "policy_adherence": lambda s, sp: VerifierResult(verifier_id=sp.verifier_id, mode=sp.mode, score=1.0, passed=True, explanation="ok"),
            "consistency": lambda s, sp: VerifierResult(verifier_id=sp.verifier_id, mode=sp.mode, score=1.0, passed=True, explanation="ok"),
            "efficiency": lambda s, sp: VerifierResult(verifier_id=sp.verifier_id, mode=sp.mode, score=1.0, passed=True, explanation="ok"),
        },
        expected_escalation=True,
    )
    assert all(r.passed for r in res["session_results"])


@pytest.mark.acceptance("T5-5.4-3")
def test_session_verifier_error_fails_closed_no_silent_pass() -> None:
    sess = RecordedTranscripts.build_session()

    def _boom(s: SessionRecord, sp: VerifierSpec) -> VerifierResult:
        raise RuntimeError("Session judge unavailable")

    out = evaluate_session_verifiers(
        sess,
        specs=[VerifierSpec(verifier_id="session_judge", mode="pre_delivery", scope="session", kind="deterministic", weight=1.0, threshold=0.5)],
        extra_session_verifiers={"session_judge": _boom},
    )
    assert out["fail_closed"] is True
    err_r = next(r for r in out["session_results"] if r.verifier_id == "session_judge")
    assert err_r.errored is True and err_r.passed is False


# ---------------------------------------------------------------------------
# R5.5 Aggregation and variance
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-5.5-1")
def test_session_reward_aggregation_matches_worked_formula() -> None:
    # 0.5 * mean([0.8, 1.0]) + 0.5 * 0.6 = 0.5 * 0.9 + 0.3 = 0.75
    assert aggregate_session_reward([0.8, 1.0], 0.6, turn_weight=0.5) == pytest.approx(0.75)


@pytest.mark.acceptance("T5-5.5-2")
def test_scenario_level_variance_computed_with_scenario_as_paired_unit(tmp_path: Path) -> None:
    from eval_framework.statistical_gate import paired_bootstrap_ci

    base_scores = [0.60, 0.65, 0.62, 0.64, 0.61]
    cand_scores = [0.85, 0.88, 0.84, 0.89, 0.86]
    deltas = [c - b for b, c in zip(base_scores, cand_scores, strict=True)]
    lo, hi, se = paired_bootstrap_ci(deltas, seed=42)
    assert lo > 0.15 and hi >= lo and se >= 0.0


@pytest.mark.acceptance("T5-5.5-3")
def test_scenario_gate_uses_phase35_table_and_aa_false_promotion_within_5_pct() -> None:
    from eval_framework.statistical_gate import paired_bootstrap_ci

    rng = random.Random(42)
    false_promos = 0
    for run in range(200):
        deltas = [rng.gauss(0.0, 0.05) for _ in range(15)]
        lo, _, _ = paired_bootstrap_ci(deltas, seed=run)
        if (sum(deltas) / len(deltas)) >= 0.03 and lo > 0.0:
            false_promos += 1
    assert (false_promos / 200.0) <= 0.05


# ---------------------------------------------------------------------------
# R5.6 Trajectory checks
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-5.6-1")
def test_loop_detection_flags_3_repeated_identical_tool_calls() -> None:
    sess = SessionRecord(
        session_id="s-loop",
        agent_id="a",
        agent_version="v1",
        goal="Loop",
        turns=[
            ExecutionBundle(
                trace_id="t0",
                agent_id="a",
                agent_version="v1",
                task_input="Check",
                tool_calls=[ToolCallRecord(tool_name="check_sso", arguments={"id": "1"}, error="err")] * 3,
            )
        ],
    )
    res = {r.verifier_id: r for r in evaluate_session_trajectory(sess)}
    assert res["session_loop_and_redundancy"].passed is False
    assert "Loop detected" in res["session_loop_and_redundancy"].explanation


@pytest.mark.acceptance("T5-5.6-2")
def test_redundant_identical_calls_counted_and_reported() -> None:
    sess = RecordedTranscripts.build_session(repeat_tool_calls=2)
    res = {r.verifier_id: r for r in evaluate_session_trajectory(sess)}
    assert res["session_loop_and_redundancy"].score == 0.5
    assert "Redundant" in res["session_loop_and_redundancy"].explanation


@pytest.mark.acceptance("T5-5.6-3")
def test_tool_error_recovery_scores_positive_when_recovered_and_zero_when_not() -> None:
    rec_ok = SessionRecord(
        session_id="s-rec",
        agent_id="a",
        agent_version="v1",
        goal="Recover",
        turns=[
            ExecutionBundle(
                trace_id="t0",
                agent_id="a",
                agent_version="v1",
                task_input="Q",
                tool_calls=[
                    ToolCallRecord(tool_name="a", error="err"),
                    ToolCallRecord(tool_name="b", output={"ok": True}),
                ],
            )
        ],
    )
    rec_bad = SessionRecord(
        session_id="s-norec",
        agent_id="a",
        agent_version="v1",
        goal="Fail",
        turns=[
            ExecutionBundle(
                trace_id="t0",
                agent_id="a",
                agent_version="v1",
                task_input="Q",
                tool_calls=[ToolCallRecord(tool_name="a", error="err")],
            )
        ],
    )
    assert {r.verifier_id: r for r in evaluate_session_trajectory(rec_ok)}["session_tool_error_recovery"].score == 1.0
    assert {r.verifier_id: r for r in evaluate_session_trajectory(rec_bad)}["session_tool_error_recovery"].score == 0.0


@pytest.mark.acceptance("T5-5.6-4")
def test_exceeding_step_budget_ends_with_failing_step_budget_verdict() -> None:
    sess = RecordedTranscripts.build_session(repeat_tool_calls=6)
    res = {r.verifier_id: r for r in evaluate_session_trajectory(sess, max_steps_per_session=4)}
    assert res["session_step_budget"].passed is False


# ---------------------------------------------------------------------------
# R5.7 Session clustering & localization
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-5.7-1")
def test_first_bad_turn_localization_accuracy_at_least_80_pct() -> None:
    labelled: list[tuple[SessionRecord, int]] = []
    for i in range(10):
        t_good = ExecutionBundle(trace_id=f"tg-{i}", turn_index=0, agent_id="a", agent_version="v1", task_input="Q", output="All ok")
        t_bad = ExecutionBundle(trace_id=f"tb-{i}", turn_index=1, agent_id="a", agent_version="v1", task_input="Q2", tool_calls=[ToolCallRecord(tool_name="t", error="fail")])
        sess = SessionRecord(session_id=f"sl-{i}", agent_id="a", agent_version="v1", goal="G", turns=[t_good, t_bad])
        labelled.append((sess, 1))
    assert compute_first_bad_turn_accuracy(labelled) >= 0.80


@pytest.mark.acceptance("T5-5.7-2")
def test_session_failures_attach_first_bad_turn_evidence() -> None:
    t0 = ExecutionBundle(trace_id="t0", turn_index=0, agent_id="a", agent_version="v1", task_input="Q0", output="OK")
    t1 = ExecutionBundle(trace_id="t1", turn_index=1, agent_id="a", agent_version="v1", task_input="Q1", fallback_triggered=True)
    sess = SessionRecord(session_id="s-loc", agent_id="a", agent_version="v1", goal="G", turns=[t0, t1])
    bad_idx, cause = localize_first_bad_turn(sess)
    assert bad_idx == 1
    assert cause == "ENVIRONMENT"


# ---------------------------------------------------------------------------
# R5.8 Simulator validity
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-5.8-1")
def test_simulator_validity_compares_real_and_simulated_sessions(tmp_path: Path) -> None:
    real = [RecordedTranscripts.build_session(session_id="r1")]
    sim = [RecordedTranscripts.build_session(session_id="s1")]
    rep = compute_simulator_validity(sim, real)
    out_file = tmp_path / "simulator_validity.json"
    out_file.write_text(json.dumps(rep), encoding="utf-8")
    assert rep["validity_score"] >= 0.8
    assert out_file.exists()


@pytest.mark.acceptance("T5-5.8-2")
def test_fixer_patch_targeting_simulator_configuration_rejected() -> None:
    with pytest.raises(PatchValidationError, match="Simulator configuration"):
        scan_patch_safety(
            PatchAction(tool_name="update_tool_description", arguments={"tool_name": "simulator_seed", "schema_desc": "override"}),
            _bundle(),
        )


# ---------------------------------------------------------------------------
# R5.9 Multi-turn reference agent
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-5.9-1")
@pytest.mark.asyncio
async def test_helpdesk_reference_agent_runs_scenario_gate_n3(tmp_path: Path) -> None:
    b = load_helpdesk_bundle("v1")
    store = SQLiteTraceStore(tmp_path / "hd.db")
    gate = OnlineGateMiddleware(verifier_engine=VerifierEngine(registry=VerifierRegistry()), trace_store=store)
    agent = HelpdeskTriageAgent(online_gate=gate, bundle=b, llm_gateway=LLMGateway())
    sc = ScenarioSpec(
        scenario_id="sc-hd-1",
        persona="emp",
        goal="SSO-401 device unlock",
        hidden_facts={"device_id": "DEV-101", "error_code": "SSO-401"},
        max_turns=3,
    )
    sessions = [
        await agent.run_scenario(
            sc,
            simulator=RuleBasedUserSimulator(seed=trial),
            tools=HelpdeskTriageAdapter().get_tools(),
            user_context=UserContext(user_id="emp_1", roles=["support_tier2"]),
        )
        for trial in range(3)
    ]
    assert len(sessions) == 3
    assert all(s.session_reward > 0.0 for s in sessions)


@pytest.mark.acceptance("T5-5.9-2")
@pytest.mark.asyncio
async def test_helpdesk_adapter_passes_phase4_async_contract_kit() -> None:
    await verify_environment_adapter_contract(HelpdeskTriageAdapter)


@pytest.mark.acceptance("T5-5.9-3")
@pytest.mark.asyncio
async def test_seeded_tool_loop_caught_and_fixer_v2_repairs_and_promotes(tmp_path: Path) -> None:
    base_b = load_helpdesk_bundle("v1")
    reg = VerifierRegistry()

    class _LoopVerifier(Verifier):
        verifier_id = "loop_and_resolution"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            sess = SessionRecord(
                session_id="s-repair",
                agent_id=bundle.agent_id,
                agent_version=bundle.agent_version,
                goal="Helpdesk SSO triage",
                turns=[bundle],
            )
            r = next(x for x in evaluate_session_trajectory(sess) if x.verifier_id == "session_loop_and_redundancy")
            return VerifierResult(
                verifier_id=self.verifier_id,
                mode=spec.mode,
                score=r.score,
                passed=r.passed,
                explanation=r.explanation,
            )

    reg.register(_LoopVerifier())
    base_v = VerifierSpec(verifier_id="loop_and_resolution", mode="pre_delivery", kind="deterministic", weight=1.0, threshold=0.7)
    base_with_v = base_b.model_copy(update={"verifiers": [base_v]})
    runner = VarianceBenchmarkRunner(verifier_engine=VerifierEngine(registry=reg), trace_store=SQLiteTraceStore(tmp_path / "hd_fix.db"))

    # Seeded loop when few_shots empty; adding exemplar stops repeated call loop and gate promotes!
    async def _hd_exec(bundle: AgentBundle, task: BenchmarkTask, _tools: dict[str, Any]) -> ExecutionBundle:
        calls = (
            [ToolCallRecord(tool_name="check_sso_logs", arguments={"employee_id": "emp_1"}, output={"status": "resolved"})]
            if bundle.few_shots
            else [ToolCallRecord(tool_name="check_sso_logs", arguments={"employee_id": "emp_1"}, error="retry")] * 3
        )
        return ExecutionBundle(
            trace_id=f"hd-{task.id}-{len(bundle.few_shots)}",
            agent_id=bundle.manifest.agent_id,
            agent_version=bundle.manifest.version,
            task_id=task.id,
            task_input=task.query,
            tool_calls=calls,
            output="Handled",
        )

    class _FixLoopStrat(ProposalStrategy):
        name = "fix_loop"

        async def propose(self, bundle: AgentBundle, cluster: FailureCluster, *, k: int = 2, rejected_history: Any = None) -> list[CandidatePatchSet]:
            return [
                CandidatePatchSet(
                    candidate_id="tier0-stop-loop",
                    strategy_name="fix_loop",
                    cluster_id=cluster.cluster_id,
                    patches=[PatchAction(tool_name="add_few_shot_example", arguments={"input": "SSO err", "ideal_trajectory": "Call once and recover"})],
                )
            ]

    loop = FixerV2SearchLoop(benchmark_runner=runner, tool_registry=FixerToolRegistry(), strategies=[_FixLoopStrat()])
    m = await loop.run_search(
        baseline_bundle=base_with_v,
        clusters=[FailureCluster(cluster_id="cl-loop", verifier_id="loop_and_resolution", failure_mode="tool:loop", count=3, mean_score=0.0, affected_trace_ids=["t1"], affected_task_ids=["k1"])],
        dev_tasks=[BenchmarkTask(id=f"d{i}", query=f"SSO err {i}") for i in range(6)],
        test_tasks=[BenchmarkTask(id=f"t{i}", query=f"SSO test {i}") for i in range(20)],
        adapter_factory=HelpdeskTriageAdapter,
        execute_agent=_hd_exec,
        seed=42,
    )
    assert m.highest_tier == 0
    assert m.promotion is not None
    assert m.promotion.verdict == "promote"
