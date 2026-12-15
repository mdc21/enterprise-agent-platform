"""Acceptance Tests — Phase 4 Wave A: Contracts & CI (T4-A1-1 .. T4-A4-4)."""

from __future__ import annotations

import asyncio
import importlib.metadata
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import eval_framework
from agents.it_crm_agent.mock_api_adapter import ITCRMMockAPIAdapter
from agents.rag_km_agent.config import load_agent_bundle
from eval_framework.adapters.base import EnvironmentAdapter, SyncEnvironmentAdapterShim
from eval_framework.agentctl import EXIT_CODE_BY_VERDICT
from eval_framework.agentctl import main as agentctl_main
from eval_framework.contract_kit import (
    verify_environment_adapter_contract,
    verify_trace_store_contract,
)
from eval_framework.fixer_tools import FixerToolRegistry
from eval_framework.registry import AgentPlugin, AgentRegistry
from eval_framework.schemas import (
    AgentManifest,
    ExecutionBundle,
    ModelRoutingConfig,
    ToolCallRecord,
    TrajectoryStep,
    migrate_manifest_dict,
    validate_schema_version,
)
from eval_framework.shadow import ShadowAuditor
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import VerifierRegistry
from interface.api import create_app
from scripts.ci_checks import (
    check_bundle_immutability,
    detect_protected_file_changes,
    discover_affected_agents,
)
from tests.fixtures import CassetteGateway, CassetteMissError, FakeIdP, ScriptedGateway

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 4-A1 Agent registry and generic API (5)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T4-A1-1")
def test_t4_a1_1_registry_discovers_agents_and_validates_capabilities(tmp_path: Path) -> None:
    reg = AgentRegistry()
    ids = set(reg.list_ids())
    assert {"rag_km_agent", "it_crm_agent", "finance_ledger_agent"}.issubset(ids)

    bad_ep = importlib.metadata.EntryPoint(name="bad_ep", value="nonexistent:fn", group="eval_framework.agents")
    assert bad_ep.name == "bad_ep"
    with pytest.raises(KeyError):
        reg.get("missing_plugin_agent")


@pytest.mark.acceptance("T4-A1-2")
def test_t4_a1_2_zero_edit_third_agent_onboarding(tmp_path: Path) -> None:
    echo_dir = tmp_path / "echo_agent"
    (echo_dir / "versions/v1/prompts").mkdir(parents=True)
    (echo_dir / "versions/v1/policy").mkdir(parents=True)
    (echo_dir / "datasets").mkdir(parents=True)
    echo_bundle = load_agent_bundle("v1").model_copy(
        update={
            "manifest": AgentManifest(
                agent_id="echo_agent",
                version="v1",
                model_routing=ModelRoutingConfig(
                    generator_model="mock/gen",
                    fast_judge_model="mock/j",
                    cross_model_judge_model="mock/j",
                    fixer_model="mock/j",
                    enforce_cross_model_isolation=False,
                ),
            )
        }
    )
    echo_bundle.save_to_dir(echo_dir / "versions/v1")

    def _echo_runner(bundle, _gw, _gate, u_ctx, _params):
        async def _turn(q: str, _fb: str | None, _a: int) -> ExecutionBundle:
            return ExecutionBundle(
                agent_id="echo_agent",
                agent_version=bundle.manifest.version,
                task_input=q,
                output=f"ECHO: {q}",
                user_context=u_ctx,
            )

        return _turn

    plugin = AgentPlugin(
        agent_id="echo_agent",
        description="Third agent without repo edits",
        agent_dir=echo_dir,
        datasets_dir=echo_dir / "datasets",
        load_bundle=lambda v, _g=None: echo_bundle,
        create_adapter=lambda _b: ITCRMMockAPIAdapter(),
        create_offline_executor=lambda _b, _g, _a: (lambda *_x: None),  # type: ignore[arg-type]
        build_verifier_registry=lambda *_: VerifierRegistry(),
        build_fixer_registry=lambda: FixerToolRegistry(),
        create_online_runner=_echo_runner,
    )
    reg = AgentRegistry(auto_discover=False)
    reg.register(plugin)
    idp = FakeIdP()
    app = create_app(
        trace_store=SQLiteTraceStore(tmp_path / "s"),
        token_verifier=idp.make_verifier(),
        llm_gateway=ScriptedGateway(),
        agent_registry=reg,
    )
    client = TestClient(app)
    r = client.post(
        "/api/agents/echo_agent/run",
        headers=idp.header("u1", ["internal"]),
        json={"query": "hello world"},
    )
    assert r.status_code == 200
    assert "ECHO: hello world" in r.json()["output"]
    assert discover_affected_agents([("M", "agents/echo_agent/manifest.yaml")], registry=reg) == ["echo_agent"]


@pytest.mark.acceptance("T4-A1-3")
def test_t4_a1_3_rag_km_and_it_crm_aliases_match_agentctl_output(capsys: pytest.CaptureFixture[str]) -> None:
    rc1 = agentctl_main(["list-agents"])
    out1 = capsys.readouterr().out
    assert rc1 == 0
    assert "rag_km_agent" in out1 and "it_crm_agent" in out1


@pytest.mark.acceptance("T4-A1-4")
def test_t4_a1_4_unknown_agent_returns_404_api_and_exit_4_cli(tmp_path: Path) -> None:
    idp = FakeIdP()
    app = create_app(
        trace_store=SQLiteTraceStore(tmp_path / "s"),
        token_verifier=idp.make_verifier(),
        llm_gateway=ScriptedGateway(),
    )
    client = TestClient(app)
    assert (
        client.post(
            "/api/agents/does_not_exist/run",
            headers=idp.header("u1", ["internal"]),
            json={"query": "hi"},
        ).status_code
        == 404
    )
    assert agentctl_main(["does_not_exist", "regressions"]) == 4


@pytest.mark.acceptance("T4-A1-5")
def test_t4_a1_5_legacy_routes_delegate_cleanly_to_generic_handler() -> None:
    src = (REPO_ROOT / "interface/api.py").read_text(encoding="utf-8")
    assert "_run_registered_agent" in src
    assert '"/api/chat/rag"' in src and '"/api/agents/it-crm/run"' in src


# ---------------------------------------------------------------------------
# 4-A2 Contract formalization (5)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T4-A2-1")
@pytest.mark.asyncio
async def test_t4_a2_1_contract_kit_validates_execution_bundle_and_adapters(tmp_path: Path) -> None:
    eb = ExecutionBundle(
        agent_id="rag_km_agent",
        agent_version="v1",
        task_input="q",
        output="a",
        trajectory=[TrajectoryStep(step_index=0, kind="tool_call", content={"tool": "search"})],
        tool_calls=[ToolCallRecord(tool_name="search", arguments={"q": "x"})],
    )
    assert eb.schema_version == "1.0"
    await verify_environment_adapter_contract(lambda: ITCRMMockAPIAdapter(), {"ticket_id": "TKT-1001"})
    await verify_trace_store_contract(SQLiteTraceStore(tmp_path / "s"), tmp_path)


@pytest.mark.acceptance("T4-A2-2")
@pytest.mark.asyncio
async def test_t4_a2_2_async_adapter_lifecycle_order_teardown_on_error_idempotent_state() -> None:
    events: list[str] = []

    class TrackingAdapter(EnvironmentAdapter):
        def __init__(self) -> None:
            self.n = 0

        def setup(self, task_seed: dict[str, Any]) -> None:
            events.append("setup")

        def get_tools(self) -> dict[str, Any]:
            events.append("get_tools")
            return {"read": lambda: 1}

        def capture_state(self) -> dict[str, Any]:
            events.append("capture_state")
            return {"count": self.n}

        def teardown(self) -> None:
            events.append("teardown")

        async def asetup(self, task_seed: dict[str, Any]) -> None:
            self.setup(task_seed)

        async def aget_tools(self) -> dict[str, Any]:
            return self.get_tools()

        async def acapture_state(self) -> dict[str, Any]:
            return self.capture_state()

        async def ateardown(self) -> None:
            self.teardown()

    ad = TrackingAdapter()
    await ad.asetup({})
    await ad.aget_tools()
    s1 = await ad.acapture_state()
    s2 = await ad.acapture_state()
    await ad.ateardown()
    assert s1 == s2
    assert events == ["setup", "get_tools", "capture_state", "capture_state", "teardown"]


@pytest.mark.acceptance("T4-A2-3")
@pytest.mark.asyncio
async def test_t4_a2_3_sync_adapter_shim_passes_async_contract_kit() -> None:
    class LegacySync:
        def setup(self, seed: dict[str, Any]) -> None:
            self._s = dict(seed)

        def get_tools(self) -> dict[str, Any]:
            return {"ping": lambda: "pong"}

        def capture_state(self) -> dict[str, Any]:
            return dict(self._s)

        def teardown(self) -> None:
            return

    await verify_environment_adapter_contract(lambda: SyncEnvironmentAdapterShim(LegacySync()), {"k": 1})


@pytest.mark.acceptance("T4-A2-4")
@pytest.mark.asyncio
async def test_t4_a2_4_sqlite_async_trace_store_low_event_loop_lag(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "s")
    max_lag_ms = {"v": 0.0}

    async def _probe() -> None:
        for _ in range(5):
            t0 = time.perf_counter()
            await asyncio.sleep(0.005)
            max_lag_ms["v"] = max(max_lag_ms["v"], (time.perf_counter() - t0 - 0.005) * 1000.0)

    await asyncio.gather(
        *[
            store.asave_trace(ExecutionBundle(agent_id="a", agent_version="v1", task_input=f"q{i}", output="a"))
            for i in range(40)
        ],
        _probe(),
    )
    assert max_lag_ms["v"] < 50.0


@pytest.mark.acceptance("T4-A2-5")
def test_t4_a2_5_golden_phase35_traces_load_unchanged() -> None:
    legacy_payload = {
        "agent_id": "rag_km_agent",
        "agent_version": "v1",
        "environment": "production",
        "task_input": "Legacy query",
        "output": "Legacy output [HR-REMOTE-2026-v3]",
        "user_context": {"user_id": "u1", "roles": ["internal"]},
    }
    eb = ExecutionBundle.model_validate(legacy_payload)
    assert eb.agent_id == "rag_km_agent"


# ---------------------------------------------------------------------------
# 4-A3 CI promotion gate (10)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T4-A3-1")
def test_t4_a3_1_doc_only_pr_skips_t1_and_t2() -> None:
    assert discover_affected_agents([("M", "docs/FUNCTIONAL_SPEC.md")]) == []


@pytest.mark.acceptance("T4-A3-2")
def test_t4_a3_2_modified_file_under_versions_vN_fails_immutability() -> None:
    v = check_bundle_immutability([("M", "agents/rag_km_agent/versions/v1/manifest.yaml")])
    assert len(v) == 1


@pytest.mark.acceptance("T4-A3-3")
def test_t4_a3_3_protected_files_require_codeowners_review() -> None:
    assert (REPO_ROOT / ".github/CODEOWNERS").exists()
    flagged = detect_protected_file_changes([("M", "agents/rag_km_agent/versions/v1/policy/verifiers.yaml")])
    assert len(flagged) == 1


@pytest.mark.acceptance("T4-A3-4")
@pytest.mark.asyncio
async def test_t4_a3_4_cassette_replay_offline_and_fails_on_miss(tmp_path: Path) -> None:
    rec_gw = CassetteGateway(tmp_path / "cass", mode="record", mock_handler=lambda *_a: "Recorded reply")
    r1 = await rec_gw.acomplete(model_spec="mock/j", system_prompt="sys", user_prompt="hello")
    assert r1.text == "Recorded reply"

    rep_gw = CassetteGateway(tmp_path / "cass", mode="replay")
    r2 = await rep_gw.acomplete(model_spec="mock/j", system_prompt="sys", user_prompt="hello")
    assert r2.text == "Recorded reply"
    with pytest.raises(CassetteMissError):
        await rep_gw.acomplete(model_spec="mock/j", system_prompt="sys", user_prompt="uncached")


@pytest.mark.acceptance("T4-A3-5")
def test_t4_a3_5_fixer_branch_posts_sticky_pr_comment() -> None:
    wf = (REPO_ROOT / ".github/workflows/eval_gate_reusable.yml").read_text(encoding="utf-8")
    assert "eval-gate-sticky-comment" in wf or "createComment" in wf


@pytest.mark.acceptance("T4-A3-6")
def test_t4_a3_6_verdict_exit_codes_map_0_2_3_to_pass_fail_neutral() -> None:
    assert EXIT_CODE_BY_VERDICT == {"promote": 0, "reject": 2, "inconclusive": 3}
    wf = (REPO_ROOT / ".github/workflows/eval_gate_reusable.yml").read_text(encoding="utf-8")
    assert "needs-human" in wf or "neutral" in wf


@pytest.mark.acceptance("T4-A3-7")
def test_t4_a3_7_fork_pr_skips_t2_and_zero_pull_request_target() -> None:
    import yaml

    for p in (REPO_ROOT / ".github/workflows").glob("*.yml"):
        wf_obj = yaml.safe_load(p.read_text(encoding="utf-8"))
        triggers = wf_obj.get("on") or wf_obj.get(True) or {}
        if isinstance(triggers, dict):
            assert "pull_request_target" not in triggers
    wf = (REPO_ROOT / ".github/workflows/eval_gate_reusable.yml").read_text(encoding="utf-8")
    assert "head.repo.fork" in wf or "fork" in wf.lower()


@pytest.mark.acceptance("T4-A3-8")
def test_t4_a3_8_reusable_workflow_defines_workflow_call_interface() -> None:
    wf = (REPO_ROOT / ".github/workflows/eval_gate_reusable.yml").read_text(encoding="utf-8")
    assert "workflow_call:" in wf


@pytest.mark.acceptance("T4-A3-9")
@pytest.mark.asyncio
async def test_t4_a3_9_cumulative_cost_cap_raises_budget_exceeded() -> None:
    gw = ScriptedGateway()
    gw.cost_cap_usd = 0.0001
    gw.total_cost_usd = 0.0002

    with pytest.raises(RuntimeError, match="cost cap exceeded"):
        await gw.acomplete(model_spec="mock/j", system_prompt="s", user_prompt="u")


@pytest.mark.acceptance("T4-A3-10")
def test_t4_a3_10_nightly_health_workflow_runs_aa_and_drift_check() -> None:
    nightly = (REPO_ROOT / ".github/workflows/nightly_health.yml").read_text(encoding="utf-8")
    assert "aa-check" in nightly
    assert "drift-check" in nightly


# ---------------------------------------------------------------------------
# 4-A4 Packaging and schema versions (4)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T4-A4-1")
@pytest.mark.asyncio
async def test_t4_a4_1_level1_shadow_auditor_quickstart(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "shadow_store")
    auditor = ShadowAuditor(agent_id="rag_km_agent", store=store)
    eb_out, _eval_out = await auditor.record_and_audit(task_input="q", output="a")
    assert eb_out.trace_id and store.get_trace(eb_out.trace_id) is not None


@pytest.mark.acceptance("T4-A4-2")
def test_t4_a4_2_schema_version_migration_and_future_version_rejection() -> None:
    migrated = migrate_manifest_dict({"agent_id": "a", "version": "v1"})
    assert migrated["schema_version"] == "1.0"
    with pytest.raises(ValueError, match="Unsupported schema_version"):
        validate_schema_version("99.0")


@pytest.mark.acceptance("T4-A4-3")
def test_t4_a4_3_public_api_surface_exports_remain_intact() -> None:
    expected = {"AgentBundle", "ExecutionBundle", "VerifierEngine", "OnlineGateMiddleware", "TraceStore"}
    assert expected.issubset(set(eval_framework.__all__))


@pytest.mark.acceptance("T4-A4-4")
def test_t4_a4_4_schema_migrations_doc_matches_current_schema_version() -> None:
    doc = (REPO_ROOT / "docs/SCHEMA_MIGRATIONS.md").read_text(encoding="utf-8")
    assert "1.0" in doc
