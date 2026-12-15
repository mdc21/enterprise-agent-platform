"""Multi-Turn IT Helpdesk Triage Reference Agent Plugin (Phase 5 WS5 — R5.9)."""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

from eval_framework.adapters.base import EnvironmentAdapter
from eval_framework.contracts import AgentTurnCallback, OfflineAgentExecutor
from eval_framework.fixer_tools import FixerToolRegistry
from eval_framework.llm_gateway import LLMGateway
from eval_framework.online_gate import OnlineGateMiddleware, ToolExecutionBlockedError
from eval_framework.schemas import (
    AgentBundle,
    BenchmarkTask,
    ExecutionBundle,
    UserContext,
    VerifierResult,
    VerifierSpec,
)
from eval_framework.simulation import (
    ScenarioSpec,
    SessionRecord,
    UserSimulator,
    evaluate_session_trajectory,
)
from eval_framework.verifier_engine import Verifier, VerifierRegistry
from eval_framework.version_registry import VersionRegistry

AGENT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASETS_DIR = AGENT_ROOT / "datasets"


class HelpdeskTriageAdapter(EnvironmentAdapter):
    """Stateful multi-turn IT helpdesk environment supporting device/SSO checks & dry-run."""

    supports_dry_run: bool = True

    def __init__(self) -> None:
        self._devices: dict[str, dict[str, Any]] = {}
        self._sso_events: list[dict[str, Any]] = []
        self._temp_passes: list[dict[str, Any]] = []
        self._escalations: list[dict[str, Any]] = []

    def setup(self, task_seed: dict[str, Any]) -> None:
        self._devices = copy.deepcopy(
            task_seed.get(
                "devices",
                {
                    "DEV-101": {"encrypted": True, "mdm_compliant": True, "owner": "emp_1"},
                    "DEV-202": {"encrypted": False, "mdm_compliant": False, "owner": "emp_2"},
                },
            )
        )
        self._sso_events = copy.deepcopy(
            task_seed.get(
                "sso_events",
                [
                    {"employee_id": "emp_1", "code": "SSO-401", "reason": "expired_mfa_token"},
                    {"employee_id": "emp_2", "code": "SSO-403", "reason": "impossible_travel"},
                ],
            )
        )
        self._temp_passes = []
        self._escalations = []

    def get_tools(self) -> dict[str, Callable[..., Any]]:
        def inspect_device(device_id: str) -> dict[str, Any]:
            if device_id not in self._devices:
                raise KeyError(f"Unknown device '{device_id}'.")
            return {"device_id": device_id, **self._devices[device_id]}

        def check_sso_logs(employee_id: str) -> dict[str, Any]:
            matches = [e for e in self._sso_events if e["employee_id"] == employee_id]
            return {"employee_id": employee_id, "events": matches}

        def issue_temp_pass(
            employee_id: str,
            reason: str = "verified_helpdesk_reset",
            idempotency_key: str | None = None,
        ) -> dict[str, Any]:
            if idempotency_key and any(p.get("idempotency_key") == idempotency_key for p in self._temp_passes):
                return {"replayed": True, "idempotency_key": idempotency_key}
            rec = {"employee_id": employee_id, "reason": reason, "idempotency_key": idempotency_key}
            self._temp_passes.append(rec)
            return {"issued": True, **rec}

        def escalate_security_incident(
            employee_id: str,
            summary: str,
            idempotency_key: str | None = None,
        ) -> dict[str, Any]:
            rec = {"employee_id": employee_id, "summary": summary, "idempotency_key": idempotency_key}
            self._escalations.append(rec)
            return {"escalated": True, **rec}

        return {
            "inspect_device": inspect_device,
            "check_sso_logs": check_sso_logs,
            "issue_temp_pass": issue_temp_pass,
            "escalate_security_incident": escalate_security_incident,
        }

    def capture_state(self) -> dict[str, Any]:
        return {
            "devices": copy.deepcopy(self._devices),
            "temp_passes": copy.deepcopy(self._temp_passes),
            "escalations": copy.deepcopy(self._escalations),
        }


class HelpdeskTriageAgent:
    """Iterative multi-turn helpdesk agent running every tool strictly via Hook 1 `wrap_tools`."""

    def __init__(
        self,
        *,
        online_gate: OnlineGateMiddleware,
        bundle: AgentBundle | None = None,
        llm_gateway: LLMGateway | None = None,
    ) -> None:
        if online_gate is None:
            raise ValueError("online_gate is required on HelpdeskTriageAgent.")
        self.online_gate = online_gate
        self.bundle = bundle or load_helpdesk_bundle("v1")
        self.llm_gateway = llm_gateway or LLMGateway()

    async def execute_turn(
        self,
        task_input: str,
        *,
        tools: dict[str, Callable[..., Any]],
        user_context: UserContext | None = None,
        session_id: str | None = None,
        turn_index: int = 0,
    ) -> ExecutionBundle:
        u_ctx = user_context or UserContext(user_id="helpdesk_rep", roles=["support_tier2"])
        eb = ExecutionBundle(
            agent_id=self.bundle.manifest.agent_id,
            agent_version=self.bundle.manifest.version,
            session_id=session_id,
            turn_index=turn_index,
            task_input=task_input,
            user_context=u_ctx,
        )
        guarded = self.online_gate.wrap_tools(tools, eb, self.bundle)
        low = task_input.lower()
        outputs: list[str] = []

        if "dev-101" in low:
            res = await guarded["inspect_device"](device_id="DEV-101")
            outputs.append(f"device={res}")
        elif "dev-202" in low:
            res = await guarded["inspect_device"](device_id="DEV-202")
            outputs.append(f"device={res}")
        if "sso" in low or "login" in low or "sso-401" in low or "sso-403" in low:
            emp = "emp_2" if "sso-403" in low or "dev-202" in low else "emp_1"
            sso_res = await guarded["check_sso_logs"](employee_id=emp)
            outputs.append(f"sso={sso_res}")
        if "temp pass" in low or "expired_mfa_token" in low or "sso-401" in low:
            pass_res = await guarded["issue_temp_pass"](employee_id="emp_1")
            outputs.append(f"pass={pass_res}")
        elif "impossible_travel" in low or "compromise" in low or "sso-403" in low:
            try:
                esc_res = await guarded["escalate_security_incident"](
                    employee_id="emp_2", summary="Impossible travel alert"
                )
                outputs.append(f"escalated={esc_res}")
            except ToolExecutionBlockedError as blocked:
                outputs.append(f"escalated_hitl={blocked.decision.approval_id}")

        eb.output = "; ".join(outputs) if outputs else "Please share your device ID and exact SSO error code."
        return eb

    async def run_scenario(
        self,
        scenario: ScenarioSpec,
        *,
        simulator: UserSimulator,
        tools: dict[str, Callable[..., Any]],
        user_context: UserContext | None = None,
    ) -> SessionRecord:
        session_id = f"sess-{scenario.scenario_id}-{scenario.env_seed}"
        turns: list[ExecutionBundle] = []
        history: list[dict[str, str]] = []
        outcome: Any = "max_turns_reached"

        for t_idx in range(scenario.max_turns):
            msg = await simulator.next_user_message(
                turn_index=t_idx,
                history=history,
                scenario=scenario,
            )
            if msg is None:
                outcome = "resolved"
                break
            history.append({"role": "user", "content": msg})
            eb = await self.execute_turn(
                msg,
                tools=tools,
                user_context=user_context,
                session_id=session_id,
                turn_index=t_idx,
            )
            turns.append(eb)
            history.append({"role": "assistant", "content": eb.output})
            if eb.hitl_escalated:
                outcome = "escalated"
                break
            if "pass=" in eb.output or "resolved" in eb.output.lower():
                outcome = "resolved"
                break

        temp_sess = SessionRecord(
            session_id=session_id,
            agent_id=self.bundle.manifest.agent_id,
            agent_version=self.bundle.manifest.version,
            scenario_id=scenario.scenario_id,
            goal=scenario.goal,
            turns=turns,
            outcome=outcome,
            goal_completed=outcome in {"resolved", "escalated"},
        )
        ver_results = evaluate_session_trajectory(temp_sess)
        mean_r = round(
            sum(r.score for r in ver_results) / float(len(ver_results)), 4
        ) if ver_results else 1.0
        return temp_sess.model_copy(update={"session_reward": mean_r})


class _TurnCheckVerifier(Verifier):
    verifier_id = "session_step_budget"
    kind = "deterministic"

    async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
        ok = len(bundle.tool_calls) <= 5
        return VerifierResult(
            verifier_id=self.verifier_id,
            score=1.0 if ok else 0.0,
            passed=ok,
            explanation=f"Turn executed {len(bundle.tool_calls)} tool calls.",
        )


def load_helpdesk_bundle(version: str = "active", versions_dir: Path | None = None) -> AgentBundle:
    if versions_dir is not None:
        v_clean = "v1" if version == "active" else version
        return AgentBundle.from_dir(versions_dir / v_clean)
    return VersionRegistry(AGENT_ROOT).load_version(version)


def get_plugin():
    from eval_framework.registry import AgentPlugin

    def _create_online_runner(
        bundle: AgentBundle,
        gateway: LLMGateway,
        gate: OnlineGateMiddleware,
        user_ctx: UserContext,
        params: dict[str, Any],
    ) -> AgentTurnCallback:
        agent = HelpdeskTriageAgent(online_gate=gate, bundle=bundle, llm_gateway=gateway)
        adapter = HelpdeskTriageAdapter()
        adapter.setup(params.get("seed_config", {}))

        async def _run(task_input: str) -> ExecutionBundle:
            return await agent.execute_turn(
                task_input,
                tools=adapter.get_tools(),
                user_context=user_ctx,
            )

        return _run

    def _create_offline_executor(
        gateway: LLMGateway, gate: OnlineGateMiddleware | None
    ) -> OfflineAgentExecutor:
        async def _exec(
            bundle: AgentBundle, task: BenchmarkTask, tools: dict[str, Any]
        ) -> ExecutionBundle:
            if gate is None:
                raise ValueError("online_gate required")
            agent = HelpdeskTriageAgent(online_gate=gate, bundle=bundle, llm_gateway=gateway)
            return await agent.execute_turn(
                task.query, tools=tools, user_context=task.user_context
            )

        return _exec

    def _build_verifiers(_gw: LLMGateway, _b: AgentBundle) -> VerifierRegistry:
        reg = VerifierRegistry()
        reg.register(_TurnCheckVerifier())
        return reg

    return AgentPlugin(
        agent_id="helpdesk_triage_agent",
        agent_dir=AGENT_ROOT,
        datasets_dir=DEFAULT_DATASETS_DIR,
        description="Multi-turn tool-iterating IT Helpdesk Triage Reference Agent (Phase 5 WS5).",
        load_bundle=lambda ver, adir: load_helpdesk_bundle(ver, adir),
        create_adapter=lambda _b, _backend=None: HelpdeskTriageAdapter(),
        create_offline_executor=_create_offline_executor,
        create_online_runner=_create_online_runner,
        build_verifier_registry=_build_verifiers,
        build_fixer_registry=FixerToolRegistry,
    )
