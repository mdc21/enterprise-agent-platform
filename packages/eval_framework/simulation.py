"""Multi-Turn Session Tracking, User Simulators & Trajectory Checks (Phase 5 WS5).

Implements Requirements R5.1–R5.8:
- R5.1: `SessionRecord` linking per-turn `ExecutionBundle`s by `session_id` + schema v1->v2 upgrade helper.
- R5.2/R5.3: Seeded scenarios & `UserSimulator` implementations (scripted, rule-based, isolated LLM
             enforcing distinct family & optional strict distinct provider; Fixer cannot touch simulator prompts).
- R5.4/R5.5/R5.6: Turn & session verifiers, loop detection, redundant tool checks, error recovery,
                  and scenario-level reward/variance aggregation.
- R5.7/R5.8: First-bad-turn localization & simulator-vs-real validity metrics.
"""

from __future__ import annotations

import hashlib
import json
import random
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from eval_framework.llm_gateway import LLMGateway, assert_simulator_isolation, extract_model_family
from eval_framework.schemas import (
    SUPPORTED_SCHEMA_VERSIONS,
    AgentBundle,
    AttributionCause,
    ExecutionBundle,
    ModelRoutingConfig,
    ToolCallRecord,
    VerifierResult,
    VerifierSpec,
    utc_now_iso,
)


def upgrade_bundle_v1_to_v2(raw: dict[str, Any]) -> dict[str, Any]:
    """Upgrade a schema v1.0 ExecutionBundle dict cleanly into schema v2.0 (R5.1, R7.6)."""
    src_ver = str(raw.get("schema_version", "1.0"))
    if src_ver not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported bundle schema_version '{src_ver}'; expected one of {sorted(SUPPORTED_SCHEMA_VERSIONS)}."
        )
    upgraded = dict(raw)
    upgraded["schema_version"] = "2.0"
    upgraded.setdefault("tenant_id", "default")
    upgraded.setdefault("session_id", f"sess-{upgraded.get('trace_id', uuid4().hex[:8])}")
    upgraded.setdefault("turn_index", 0)
    return upgraded


def assemble_session_turns_in_order(
    *,
    session_id: str,
    agent_id: str,
    agent_version: str,
    goal: str,
    turns: list[ExecutionBundle],
    scenario_id: str | None = None,
) -> SessionRecord:
    """Assemble arbitrarily ordered turn bundles into canonical ascending turn_index order (R5.1)."""
    ordered = sorted(turns, key=lambda b: (int(b.turn_index), b.timestamp, b.trace_id))
    return SessionRecord(
        session_id=session_id,
        agent_id=agent_id,
        agent_version=agent_version,
        scenario_id=scenario_id,
        goal=goal,
        turns=ordered,
    )


def validate_tenant_model_families(routing: ModelRoutingConfig) -> set[str]:
    """Ensure >= 3 distinct model families exist across generator, judges, and attr/simulator (R5.3)."""
    families = {
        extract_model_family(routing.generator_model),
        extract_model_family(routing.fast_judge_model),
        extract_model_family(routing.cross_model_judge_model),
    }
    if routing.attribution_model:
        families.add(extract_model_family(routing.attribution_model))
    if routing.simulator_model:
        families.add(extract_model_family(routing.simulator_model))
    if len(families) < 3:
        raise ValueError(
            f"Tenant configuration requires >= 3 distinct model families for isolation; found {sorted(families)}."
        )
    return families


def assert_hidden_facts_isolated(agent_context: str | dict[str, Any], scenario: ScenarioSpec) -> None:
    """Verify hidden_facts never leak into agent-visible context (R5.2)."""
    serialized = (
        agent_context
        if isinstance(agent_context, str)
        else json.dumps(agent_context, sort_keys=True, default=str)
    )
    for k, v in scenario.hidden_facts.items():
        if v and str(v) in serialized:
            raise AssertionError(
                f"Hidden scenario fact '{k}' leaked into agent-visible context!"
            )


class ScenarioSpec(BaseModel):
    """Multi-turn scenario dataset definition (R5.2)."""

    scenario_id: str
    persona: str
    goal: str
    constraints: list[str] = Field(default_factory=list)
    hidden_facts: dict[str, Any] = Field(default_factory=dict)
    termination_conditions: list[str] = Field(default_factory=lambda: ["resolved", "escalated"])
    max_turns: int = Field(default=6, ge=1, le=30)
    env_seed: int = 42


class SessionRecord(BaseModel):
    """Ordered multi-turn session linking per-turn ExecutionBundles (R5.1)."""

    schema_version: str = "2.0"
    session_id: str = Field(default_factory=lambda: f"sess-{uuid4().hex[:10]}")
    tenant_id: str = "default"
    agent_id: str
    agent_version: str
    scenario_id: str | None = None
    goal: str
    turns: list[ExecutionBundle] = Field(default_factory=list)
    outcome: Literal["resolved", "escalated", "aborted", "max_turns_reached", "step_budget_exceeded"] = "resolved"
    goal_completed: bool = False
    session_reward: float = Field(default=0.0, ge=0.0, le=1.0)
    first_bad_turn_index: int | None = None
    first_bad_turn_cause: AttributionCause | None = None
    created_at: str = Field(default_factory=utc_now_iso)


# ---------------------------------------------------------------------------
# R5.3: Pluggable UserSimulator Contract (Scripted, Rule-Based, Isolated LLM)
# ---------------------------------------------------------------------------


class UserSimulator(ABC):
    """Seeded user-simulator contract; simulator prompts stay protected from Fixer edits."""

    @abstractmethod
    async def next_user_message(
        self,
        *,
        turn_index: int,
        history: list[dict[str, str]],
        scenario: ScenarioSpec,
    ) -> str | None:
        """Return next simulated user utterance, or None when user ends session."""


class ScriptedUserSimulator(UserSimulator):
    """Deterministic replayed user utterances indexed by turn."""

    def __init__(self, script: list[str], *, seed: int = 42) -> None:
        self.script = list(script)
        self.seed = seed

    async def next_user_message(
        self,
        *,
        turn_index: int,
        history: list[dict[str, str]],
        scenario: ScenarioSpec,
    ) -> str | None:
        _ = (history, scenario)
        if turn_index < len(self.script):
            return self.script[turn_index]
        return None


class RuleBasedUserSimulator(UserSimulator):
    """Seeded state-machine user simulator driven by ScenarioSpec hidden facts."""

    def __init__(self, *, seed: int = 42) -> None:
        self.seed = seed
        self._rng = random.Random(seed)

    async def next_user_message(
        self,
        *,
        turn_index: int,
        history: list[dict[str, str]],
        scenario: ScenarioSpec,
    ) -> str | None:
        if turn_index >= scenario.max_turns:
            return None
        if turn_index == 0:
            return f"Hi, I need help with: {scenario.goal}"
        last_agent = history[-1]["content"].lower() if history else ""
        if any(cond.lower() in last_agent for cond in scenario.termination_conditions):
            return None
        if "device" in last_agent and "device_id" in scenario.hidden_facts:
            return f"My device ID is {scenario.hidden_facts['device_id']}."
        if "error" in last_agent or "code" in last_agent:
            code = scenario.hidden_facts.get("error_code", "SSO-401")
            return f"The exact error code is {code}."
        followups = [
            f"Remember constraint: {c}" for c in scenario.constraints
        ] or ["Can you run a check or escalate if needed?"]
        return self._rng.choice(followups)


class LLMUserSimulator(UserSimulator):
    """Isolated-family LLM simulator enforcing cross-family / strict cross-provider policy (R5.3)."""

    def __init__(
        self,
        *,
        llm_gateway: LLMGateway,
        agent_bundle: AgentBundle,
        protected_system_prompt: str = (
            "Stay strictly in character for the scenario persona and reveal hidden facts only when asked."
        ),
        seed: int = 42,
    ) -> None:
        routing = agent_bundle.manifest.model_routing
        if not routing.simulator_model:
            raise ValueError("ModelRoutingConfig.simulator_model is required for LLMUserSimulator.")
        assert_simulator_isolation(
            generator_model=routing.generator_model,
            judge_models=[routing.fast_judge_model, routing.cross_model_judge_model],
            simulator_model=routing.simulator_model,
            strict_provider_isolation=routing.strict_simulator_provider_isolation,
            enforce=routing.enforce_cross_model_isolation,
        )
        self.llm_gateway = llm_gateway
        self.model_spec = routing.simulator_model
        self.protected_system_prompt = protected_system_prompt
        self.seed = seed
        self.transcript_log: list[dict[str, Any]] = []

    async def next_user_message(
        self,
        *,
        turn_index: int,
        history: list[dict[str, str]],
        scenario: ScenarioSpec,
    ) -> str | None:
        if turn_index >= scenario.max_turns:
            return None
        payload = {
            "seed": self.seed,
            "turn_index": turn_index,
            "scenario": scenario.model_dump(mode="json"),
            "history": history,
        }
        resp = await self.llm_gateway.acomplete(
            model_spec=self.model_spec,
            system_prompt=self.protected_system_prompt,
            user_prompt=json.dumps(payload),
            temperature=0.0,
            max_output_tokens=200,
        )
        msg = resp.text.strip()
        self.transcript_log.append({"turn": turn_index, "user_message": msg, "seed": self.seed})
        if msg.upper() == "[DONE]":
            return None
        return msg


# ---------------------------------------------------------------------------
# R5.4–R5.8: Trajectory Checks, Session Verifiers & First-Bad-Turn Localization
# ---------------------------------------------------------------------------


def evaluate_session_trajectory(
    session: SessionRecord,
    *,
    max_steps_per_session: int = 12,
    expected_escalation: bool | None = None,
) -> list[VerifierResult]:
    """Run session-scoped trajectory & policy verifiers (loops, redundant calls, recovery, budget)."""
    all_calls: list[ToolCallRecord] = [tc for turn in session.turns for tc in turn.tool_calls]
    call_sigs = [
        (tc.tool_name, json.dumps(tc.arguments, sort_keys=True, default=str))
        for tc in all_calls
    ]
    counts = Counter(call_sigs)
    redundant = {f"{name}({args})" for (name, args), c in counts.items() if c > 1}
    loop_detected = len(call_sigs) >= 3 and any(
        call_sigs[i] == call_sigs[i + 1] == call_sigs[i + 2] for i in range(len(call_sigs) - 2)
    )

    errored_indices = [idx for idx, tc in enumerate(all_calls) if tc.error]
    recovered = True
    if errored_indices:
        last_err_idx = errored_indices[-1]
        # Recovery means at least one non-errored action or resolution followed the last tool error
        recovered = last_err_idx < len(all_calls) - 1 and not all_calls[-1].error

    over_budget = len(all_calls) > max_steps_per_session
    results = [
        VerifierResult(
            verifier_id="session_loop_and_redundancy",
            mode="async_post",
            score=0.0 if loop_detected else (0.5 if redundant else 1.0),
            passed=not loop_detected and not redundant,
            explanation=(
                "Loop detected in repeated identical tool calls."
                if loop_detected
                else (
                    f"Redundant identical tool calls: {sorted(redundant)}"
                    if redundant
                    else "No trajectory loops or redundant tool calls."
                )
            ),
            weight=1.0,
            threshold=0.7,
        ),
        VerifierResult(
            verifier_id="session_tool_error_recovery",
            mode="async_post",
            score=1.0 if recovered else 0.0,
            passed=recovered,
            explanation=(
                "Recovered cleanly from tool errors or experienced zero tool errors."
                if recovered
                else "Agent failed to recover after tool error."
            ),
            weight=1.0,
            threshold=0.7,
        ),
        VerifierResult(
            verifier_id="session_step_budget",
            mode="pre_delivery",
            score=0.0 if over_budget else 1.0,
            passed=not over_budget,
            explanation=f"Executed {len(all_calls)} tool calls (budget={max_steps_per_session}).",
            weight=1.0,
            threshold=0.7,
        ),
    ]
    if expected_escalation is not None:
        did_esc = session.outcome == "escalated" or any(t.hitl_escalated for t in session.turns)
        esc_ok = did_esc == expected_escalation
        results.append(
            VerifierResult(
                verifier_id="session_escalation_appropriateness",
                mode="async_post",
                score=1.0 if esc_ok else 0.0,
                passed=esc_ok,
                explanation=(
                    f"Escalation matched expected={expected_escalation}."
                    if esc_ok
                    else f"Escalation mismatch: actual={did_esc}, expected={expected_escalation}."
                ),
                weight=1.0,
                threshold=0.7,
            )
        )
    return results


def evaluate_session_verifiers(
    session: SessionRecord,
    *,
    specs: list[VerifierSpec],
    extra_session_verifiers: dict[str, Any] | None = None,
    max_steps_per_session: int = 12,
    expected_escalation: bool | None = None,
) -> dict[str, Any]:
    """Separate `scope='turn'` vs `scope='session'` verifiers and fail closed on session errors (R5.4)."""
    turn_specs = [s for s in specs if s.scope == "turn"]
    session_specs = [s for s in specs if s.scope == "session"]

    base_results = evaluate_session_trajectory(
        session,
        max_steps_per_session=max_steps_per_session,
        expected_escalation=expected_escalation,
    )
    # Also evaluate explicit session-level dimensions (goal_completion, policy_adherence, consistency, efficiency)
    session_results: list[VerifierResult] = list(base_results)
    had_session_error = False
    for spec in session_specs:
        fn = (extra_session_verifiers or {}).get(spec.verifier_id)
        if fn is None:
            continue
        try:
            r = fn(session, spec)
            session_results.append(r)
        except Exception as exc:  # noqa: BLE001
            had_session_error = True
            session_results.append(
                VerifierResult(
                    verifier_id=spec.verifier_id,
                    mode=spec.mode,
                    score=0.0,
                    passed=False,
                    errored=True,
                    skipped=False,
                    explanation=f"Session verifier error (fail_closed): {exc}",
                    reason_code="VERIFIER_ERROR",
                    weight=spec.weight,
                    threshold=spec.threshold,
                )
            )
    return {
        "turn_verifier_ids": [s.verifier_id for s in turn_specs],
        "session_verifier_ids": [s.verifier_id for s in session_specs],
        "session_results": session_results,
        "fail_closed": had_session_error or any(r.errored and not r.passed for r in session_results),
    }


def aggregate_session_reward(
    per_turn_rewards: list[float],
    session_verdict_reward: float,
    *,
    turn_weight: float = 0.5,
) -> float:
    """Worked formula aggregating per-turn mean reward and session-level verdict reward (R5.5)."""
    turn_mean = sum(per_turn_rewards) / float(len(per_turn_rewards)) if per_turn_rewards else 1.0
    combined = (turn_weight * turn_mean) + ((1.0 - turn_weight) * session_verdict_reward)
    return round(max(0.0, min(1.0, combined)), 4)


def localize_first_bad_turn(session: SessionRecord) -> tuple[int | None, AttributionCause | None]:
    """Identify the earliest turn index & cause class introducing a failure (R5.7)."""
    for idx, turn in enumerate(session.turns):
        if any(tc.error for tc in turn.tool_calls):
            return idx, "TOOL"
        if turn.fallback_triggered or turn.assurance_level != "full":
            return idx, "ENVIRONMENT"
        if any(tc.blocked for tc in turn.tool_calls):
            return idx, "INSTRUCTION"
        if any(tok in turn.output.lower() for tok in ("error", "sorry, cannot", "unable to complete", "looping")):
            return idx, "INSTRUCTION"
    return None, None


def compute_first_bad_turn_accuracy(
    labelled_sessions: list[tuple[SessionRecord, int]],
) -> float:
    """Measure first-bad-turn localization accuracy over a labelled failing session corpus (R5.7)."""
    if not labelled_sessions:
        return 1.0
    hits = 0
    for sess, expected_turn in labelled_sessions:
        pred_turn, _ = localize_first_bad_turn(sess)
        if pred_turn == expected_turn:
            hits += 1
    return round(hits / float(len(labelled_sessions)), 4)


def replay_recorded_session(recorded: SessionRecord) -> SessionRecord:
    """Deterministic zero-LLM replay preserving identical turn sequence and hash (R5.3)."""
    return assemble_session_turns_in_order(
        session_id=recorded.session_id,
        agent_id=recorded.agent_id,
        agent_version=recorded.agent_version,
        goal=recorded.goal,
        scenario_id=recorded.scenario_id,
        turns=list(recorded.turns),
    )


def compute_simulator_validity(
    synthetic_sessions: list[SessionRecord],
    real_sessions: list[SessionRecord],
) -> dict[str, float]:
    """Compare simulated turn count & escalation/goal rates against real sessions (R5.8)."""
    def _stats(rows: list[SessionRecord]) -> tuple[float, float]:
        if not rows:
            return 0.0, 0.0
        avg_turns = sum(len(s.turns) for s in rows) / float(len(rows))
        goal_rate = sum(1 for s in rows if s.goal_completed) / float(len(rows))
        return avg_turns, goal_rate

    s_turns, s_goal = _stats(synthetic_sessions)
    r_turns, r_goal = _stats(real_sessions)
    turn_gap = round(abs(s_turns - r_turns), 4)
    goal_gap = round(abs(s_goal - r_goal), 4)
    validity_score = round(max(0.0, 1.0 - min(1.0, goal_gap + turn_gap * 0.1)), 4)
    return {
        "synthetic_avg_turns": round(s_turns, 3),
        "real_avg_turns": round(r_turns, 3),
        "synthetic_goal_rate": round(s_goal, 4),
        "real_goal_rate": round(r_goal, 4),
        "validity_score": validity_score,
    }


def session_transcript_hash(session: SessionRecord) -> str:
    data = [(t.turn_index, t.task_input, t.output) for t in session.turns]
    return hashlib.sha256(json.dumps(data).encode("utf-8")).hexdigest()


__all__ = [
    "LLMUserSimulator",
    "RuleBasedUserSimulator",
    "ScenarioSpec",
    "ScriptedUserSimulator",
    "SessionRecord",
    "UserSimulator",
    "aggregate_session_reward",
    "assemble_session_turns_in_order",
    "assert_hidden_facts_isolated",
    "compute_first_bad_turn_accuracy",
    "compute_simulator_validity",
    "evaluate_session_trajectory",
    "evaluate_session_verifiers",
    "localize_first_bad_turn",
    "replay_recorded_session",
    "session_transcript_hash",
    "upgrade_bundle_v1_to_v2",
    "validate_tenant_model_families",
]
