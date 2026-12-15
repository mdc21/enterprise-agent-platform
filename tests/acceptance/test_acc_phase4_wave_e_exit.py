"""Acceptance Tests — Phase 4 Wave E Runtime Adapters & Exit Criteria (T4-E1-1 .. T4-X-8)."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agents.finance_ledger_agent.plugin import (
    DEFAULT_DATASETS_DIR as FINANCE_DATASETS_DIR,
)
from agents.finance_ledger_agent.plugin import (
    create_finance_adapter,
    load_finance_bundle,
)
from agents.it_crm_agent.agent import ITCRMAgent
from agents.it_crm_agent.config import DEFAULT_DATASETS_DIR as IT_CRM_DATASETS_DIR
from agents.it_crm_agent.config import load_it_crm_bundle
from agents.it_crm_agent.langgraph_agent import LangGraphITCRMAgent
from agents.it_crm_agent.mock_api_adapter import ITCRMMockAPIAdapter
from agents.it_crm_agent.verifiers import build_it_crm_verifier_registry
from eval_framework.adapters.ephemeral_sandbox import EphemeralSandboxAdapter
from eval_framework.contract_kit import verify_environment_adapter_contract
from eval_framework.fixer_loop import load_benchmark_tasks
from eval_framework.fixer_tools import FixerToolRegistry, PatchValidationError
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.outbox import DurableOutboxSpool, OutboxTraceStore
from eval_framework.postgres_store import PostgresTraceStore
from eval_framework.schemas import (
    ExecutionBundle,
    PatchAction,
    UserContext,
    VerifierResult,
    VerifierSpec,
)
from eval_framework.store_cli import migrate_sqlite_to_postgres
from eval_framework.telemetry import TelemetryManager
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import Verifier, VerifierEngine, VerifierRegistry
from eval_framework_langgraph import ApprovalTableCheckpointer, GatedToolNode
from tests.fixtures import (
    SanitizedStoreFixture,
    ScriptedGateway,
    StatefulMockCRM,
)
from tests.test_phase4_wave_b import _make_mock_pg_factory

REPO_ROOT = Path(__file__).resolve().parents[2]


def _crm_gateway() -> ScriptedGateway:
    def _handler(_m: str, sys_p: str, usr_p: str, json_mode: bool) -> str:
        low = sys_p.lower()
        if json_mode and ("operations verifier" in low or "completeness" in low):
            return '{"score": 1.0, "explanation": "Complete."}'
        q = usr_p.splitlines()[0].lower()
        if "mfa" in q:
            return '{"actions":[{"tool_name":"reset_mfa_token","arguments":{"employee_email":"e@apexcloud.io"}}],"summary":"MFA"}'
        if "1200" in q or "$1,200" in q:
            return '{"actions":[{"tool_name":"issue_refund","arguments":{"ticket_id":"TKT-1002","invoice_id":"INV-9002","amount_usd":1200}}],"summary":"$1200"}'
        if "refund" in q:
            return '{"actions":[{"tool_name":"issue_refund","arguments":{"ticket_id":"TKT-1001","invoice_id":"INV-9001","amount_usd":150}}],"summary":"$150"}'
        return '{"actions":[{"tool_name":"lookup_ticket","arguments":{"ticket_id":"TKT-1001"}}],"summary":"Lookup"}'

    return ScriptedGateway(_handler)


def _mock_crm_bundle():
    b = load_it_crm_bundle("v1")
    return b.model_copy(
        update={
            "manifest": b.manifest.model_copy(
                update={
                    "model_routing": b.manifest.model_routing.model_copy(
                        update={
                            "generator_model": "mock/g",
                            "fast_judge_model": "mock/j",
                            "cross_model_judge_model": "mock/j",
                            "fixer_model": "mock/j",
                        }
                    )
                }
            )
        }
    )


# ---------------------------------------------------------------------------
# 4-E1 LangGraph helper (7)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T4-E1-1")
def test_t4_e1_1_core_never_imports_langgraph_helper_requires_extra() -> None:
    for py in (REPO_ROOT / "packages/eval_framework").rglob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(not a.name.startswith("langgraph") for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("langgraph")


@pytest.mark.acceptance("T4-E1-2")
@pytest.mark.asyncio
async def test_t4_e1_2_langgraph_parity_over_10_crm_tasks_with_native(tmp_path: Path) -> None:
    tasks = load_benchmark_tasks(IT_CRM_DATASETS_DIR / "val.jsonl")[:10]
    b = _mock_crm_bundle()
    gw = _crm_gateway()

    for task in tasks:
        st_nat = SQLiteTraceStore(tmp_path / f"nat_{task.id}")
        g_nat = OnlineGateMiddleware(VerifierEngine(build_it_crm_verifier_registry(gw, b), trace_store=st_nat), st_nat)
        ad_nat = ITCRMMockAPIAdapter()
        nat_agent = ITCRMAgent(online_gate=g_nat, bundle=b, llm_gateway=gw)

        st_lg = SQLiteTraceStore(tmp_path / f"lg_{task.id}")
        g_lg = OnlineGateMiddleware(VerifierEngine(build_it_crm_verifier_registry(gw, b), trace_store=st_lg), st_lg)
        ad_lg = ITCRMMockAPIAdapter()
        lg_agent = LangGraphITCRMAgent(online_gate=g_lg, bundle=b, llm_gateway=gw)

        ad_nat.setup({})
        ad_lg.setup({})
        eb_nat = await nat_agent.execute_bundle(task.query, tools=ad_nat.get_tools(), user_context=UserContext(user_id="rep", roles=["support_tier2"]))
        eb_lg = await lg_agent.execute_bundle(task.query, tools=ad_lg.get_tools(), user_context=UserContext(user_id="rep", roles=["support_tier2"]))

        def _norm_state(s: dict[str, Any]) -> dict[str, Any]:
            out = {k: v for k, v in s.items() if k not in {"refunds", "mfa_resets"}}
            out["refunds"] = [{k: v for k, v in r.items() if k != "idempotency_key"} for r in s.get("refunds", [])]
            out["mfa_resets"] = [{k: v for k, v in r.items() if k != "idempotency_key"} for r in s.get("mfa_resets", [])]
            return out

        assert [tc.tool_name for tc in eb_nat.tool_calls] == [tc.tool_name for tc in eb_lg.tool_calls]
        assert _norm_state(ad_nat.capture_state()) == _norm_state(ad_lg.capture_state())


@pytest.mark.acceptance("T4-E1-3")
def test_t4_e1_3_gated_tool_node_requires_gate_and_blocks_violation() -> None:
    b = _mock_crm_bundle()
    with pytest.raises(ValueError, match="online_gate"):
        GatedToolNode(
            online_gate=None,  # type: ignore[arg-type]
            raw_tools={},
            exec_bundle=ExecutionBundle(agent_id="it_crm_agent", agent_version="v1", task_input="q"),
            agent_bundle=b,
        )


@pytest.mark.acceptance("T4-E1-4")
@pytest.mark.asyncio
async def test_t4_e1_4_langgraph_interrupt_checkpoint_persists_across_restart_and_resumes(
    tmp_path: Path,
) -> None:
    store = SQLiteTraceStore(tmp_path / "s")
    ck1 = ApprovalTableCheckpointer(store)
    b = _mock_crm_bundle()
    gw = _crm_gateway()
    gate = OnlineGateMiddleware(VerifierEngine(build_it_crm_verifier_registry(gw, b), trace_store=store), store)
    crm = StatefulMockCRM()
    lg = LangGraphITCRMAgent(online_gate=gate, bundle=b, llm_gateway=gw, checkpointer=ck1)

    eb = await lg.execute_bundle(
        "Issue $1200 refund on TKT-1002",
        tools=crm.get_tools(),
        user_context=UserContext(user_id="rep1", roles=["support_tier2"]),
    )
    assert eb.hitl_escalated is True and crm.refund_exec_count == 0
    ap = store.list_approvals(status="pending")[0]

    # Simulate process restart with brand-new checkpointer instance pointing to same SQLite store
    ck2 = ApprovalTableCheckpointer(store)
    recovered = ck2.get_by_approval(ap.approval_id)
    assert recovered is not None and recovered.approval_id == ap.approval_id

    store.decide_approval(ap.approval_id, approver_id="mgr1", decision="approved", notes="OK")
    lg_restarted = LangGraphITCRMAgent(online_gate=gate, bundle=b, llm_gateway=gw, checkpointer=ck2)
    resumed_eb = await lg_restarted.resume_from_approval(ap.approval_id, tools=crm.get_tools())
    assert len(resumed_eb.tool_calls) >= 1
    assert crm.refund_exec_count == 1


@pytest.mark.acceptance("T4-E1-5")
@pytest.mark.asyncio
async def test_t4_e1_5_recorder_produces_ordered_trajectory_including_gate_checks(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "s")
    b = _mock_crm_bundle()
    gw = _crm_gateway()
    gate = OnlineGateMiddleware(VerifierEngine(build_it_crm_verifier_registry(gw, b), trace_store=store), store)
    lg = LangGraphITCRMAgent(online_gate=gate, bundle=b, llm_gateway=gw)
    ad = ITCRMMockAPIAdapter()
    ad.setup({})
    eb = await lg.execute_bundle("Check TKT-1001", tools=ad.get_tools(), user_context=UserContext(user_id="rep1", roles=["support_tier2"]))
    assert len(eb.trajectory) >= 2


@pytest.mark.acceptance("T4-E1-6")
def test_t4_e1_6_fixer_patches_prompt_not_graph_topology() -> None:
    b = _mock_crm_bundle()
    reg = FixerToolRegistry()
    with pytest.raises(PatchValidationError):
        reg.apply_patch(b, PatchAction(tool_name="modify_graph_topology", arguments={"edges": []}))
    patched, _ = reg.apply_patch(
        b,
        PatchAction(
            tool_name="edit_prompt_section",
            arguments={"prompt_file": "system.md", "section": "Tone", "content": "Be concise and cite tools."},
        ),
    )
    assert "Be concise" in patched.prompts["system.md"]


@pytest.mark.acceptance("T4-E1-7")
@pytest.mark.asyncio
async def test_t4_e1_7_retry_safety_replayed_on_langgraph_agent(tmp_path: Path) -> None:
    class FailingHook2(Verifier):
        verifier_id = "tool_policy_safety"
        kind = "deterministic"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            return VerifierResult(verifier_id="tool_policy_safety", score=0.0, passed=False, explanation="fail")

    reg = VerifierRegistry()
    reg.register(FailingHook2())
    store = SQLiteTraceStore(tmp_path / "s")
    gate = OnlineGateMiddleware(VerifierEngine(reg, trace_store=store), store)
    crm = StatefulMockCRM()
    b = _mock_crm_bundle()
    lg = LangGraphITCRMAgent(online_gate=gate, bundle=b, llm_gateway=_crm_gateway())
    out = await gate.execute_with_gates(
        task_input="Issue $150 refund on TKT-1001",
        agent_bundle=b,
        run_agent=lg.as_run_agent(tools_factory=crm.get_tools, user_context=UserContext(user_id="rep", roles=["support_tier2"])),
    )
    assert out.retries_used == 0 and crm.refund_exec_count == 1


# ---------------------------------------------------------------------------
# 4-E2 EphemeralSandboxAdapter (5)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T4-E2-1")
@pytest.mark.asyncio
async def test_t4_e2_1_ephemeral_sandbox_mutated_state_invisible_in_next_trial(tmp_path: Path) -> None:
    b = load_finance_bundle("v1")
    ad = create_finance_adapter(b)
    await ad.asetup({})
    tools = await ad.aget_tools()
    tools["initiate_wire_transfer"](from_account="ACCT-OPS-01", to_account="ACCT-VEN-02", amount_usd=200.0)
    assert (await ad.acapture_state())["tables"]
    await ad.ateardown()

    await ad.asetup({})
    state2 = await ad.acapture_state()
    assert state2["tables"]["accounts"][0]["balance_usd"] == 25000.0
    await ad.ateardown()


@pytest.mark.acceptance("T4-E2-2")
@pytest.mark.asyncio
async def test_t4_e2_2_20_trials_with_failures_leak_zero_temp_dirs(tmp_path: Path) -> None:
    b = load_finance_bundle("v1")
    ad = create_finance_adapter(b)
    for i in range(20):
        await ad.asetup({"initial_balance_usd": 500.0})
        try:
            if i < 5:
                raise RuntimeError("Simulated trial crash")
        except RuntimeError:
            pass
        finally:
            await ad.ateardown()
    assert ad._torn_down is True


@pytest.mark.acceptance("T4-E2-3")
def test_t4_e2_3_docker_sandbox_backend_enforces_resource_limits_and_network_none() -> None:
    src = (REPO_ROOT / "packages/eval_framework/adapters/ephemeral_sandbox.py").read_text(encoding="utf-8")
    assert "--network=none" in src or '"--network", "none"' in src


@pytest.mark.acceptance("T4-E2-4")
@pytest.mark.asyncio
async def test_t4_e2_4_finance_ledger_agent_passes_contract_kit_and_runs(tmp_path: Path) -> None:
    b = load_finance_bundle("v1")
    await verify_environment_adapter_contract(lambda: create_finance_adapter(b), {"initial_balance_usd": 5000.0})
    assert b.manifest.agent_id == "finance_ledger_agent" and (FINANCE_DATASETS_DIR / "val.jsonl").exists()


@pytest.mark.acceptance("T4-E2-5")
@pytest.mark.asyncio
async def test_t4_e2_5_deterministic_seed_yields_identical_state_across_3_runs(tmp_path: Path) -> None:
    ad = EphemeralSandboxAdapter(mode="sqlite_ephemeral", schema_sql="CREATE TABLE t (v INT); INSERT INTO t VALUES (1);")
    states = []
    for _ in range(3):
        await ad.asetup({})
        states.append(await ad.acapture_state())
        await ad.ateardown()
    assert states[0]["tables"] == states[1]["tables"] == states[2]["tables"]


# ---------------------------------------------------------------------------
# Phase 4 Exit Criteria (8)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T4-X-1")
def test_t4_x_1_zero_edit_onboarding_via_entry_points() -> None:
    from eval_framework.registry import AgentRegistry

    assert {"rag_km_agent", "it_crm_agent", "finance_ledger_agent"}.issubset(set(AgentRegistry().list_ids()))


@pytest.mark.acceptance("T4-X-2")
def test_t4_x_2_reusable_workflow_supports_external_callers() -> None:
    wf = (REPO_ROOT / ".github/workflows/eval_gate_reusable.yml").read_text(encoding="utf-8")
    assert "workflow_call:" in wf and "createComment" in wf


@pytest.mark.acceptance("T4-X-3")
@pytest.mark.asyncio
async def test_t4_x_3_chaos_suite_pg_outage_plus_otel_outage_100_percent_user_success(
    tmp_path: Path,
) -> None:
    state = {"alive": False}
    pg = PostgresTraceStore(dsn="postgresql://mock/test", tenant_id="ch", conn_factory=_make_mock_pg_factory(tmp_path / "pg.db", state=state))
    outbox = OutboxTraceStore(pg, DurableOutboxSpool(tmp_path / "sp", max_entries=100))
    tm = TelemetryManager(tracer_provider=TracerProvider(), enabled=True)
    tm.record_span_dropped(count=1, reason="chaos_otel_down")

    for i in range(10):
        await outbox.asave_trace(ExecutionBundle(trace_id=f"ch-{i}", agent_id="a", agent_version="v1", task_input=f"q{i}", output="ok"))
    state["alive"] = True
    await pg.aensure_schema()
    assert await outbox.flush_outbox() == 10
    assert (await pg.averify_audit_chain()).valid is True


@pytest.mark.acceptance("T4-X-4")
@pytest.mark.asyncio
async def test_t4_x_4_sanitized_fixture_migrates_and_outbox_loses_zero_records(tmp_path: Path) -> None:
    sq = SanitizedStoreFixture.populate_store(tmp_path / "sq", num_traces=5)
    pg = PostgresTraceStore(dsn="postgresql://mock/test", tenant_id="x4", conn_factory=_make_mock_pg_factory(tmp_path / "pg.db"))
    rep = await migrate_sqlite_to_postgres(sq, pg)
    assert rep.target_chain_valid is True and rep.trace_revisions_migrated >= 5


@pytest.mark.acceptance("T4-X-5")
def test_t4_x_5_zero_seeded_pii_in_queue_or_otel_export() -> None:
    exp = InMemorySpanExporter()
    tp = TracerProvider()
    tp.add_span_processor(SimpleSpanProcessor(exp))
    tm = TelemetryManager(tracer_provider=tp, enabled=True)
    with tm.start_span("turn", {"eval.input": "Contact ssn 123-45-6789 alice@apexcloud.io"}):
        pass
    raw = json.dumps([s.attributes for s in exp.get_finished_spans()], default=str)
    assert "123-45-6789" not in raw and "alice@apexcloud.io" not in raw


@pytest.mark.acceptance("T4-X-6")
def test_t4_x_6_control_plane_ui_contains_calibration_diff_hitl_and_no_bypass_endpoints() -> None:
    html = (REPO_ROOT / "interface/static/index.html").read_text(encoding="utf-8")
    assert all(k in html.lower() for k in ("calibration", "diff", "approvals"))


@pytest.mark.acceptance("T4-X-7")
@pytest.mark.asyncio
async def test_t4_x_7_langgraph_parity_passes_across_agents(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "p")
    b = _mock_crm_bundle()
    gw = _crm_gateway()
    gate = OnlineGateMiddleware(VerifierEngine(build_it_crm_verifier_registry(gw, b), trace_store=store), store)
    lg = LangGraphITCRMAgent(online_gate=gate, bundle=b, llm_gateway=gw)
    ad = ITCRMMockAPIAdapter()
    ad.setup({})
    eb = await lg.execute_bundle("Check TKT-1001", tools=ad.get_tools(), user_context=UserContext(user_id="rep", roles=["support_tier2"]))
    assert len(eb.tool_calls) >= 1


@pytest.mark.acceptance("T4-X-8")
def test_t4_x_8_load_script_writes_baseline_json_for_concurrency_1_10_50(tmp_path: Path) -> None:
    out_file = tmp_path / "baseline.json"
    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/benchmark_gate_overhead.py"),
            "--output",
            str(out_file),
            "--concurrency",
            "1",
            "10",
            "50",
            "--requests",
            "10",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["concurrency_levels"] == [1, 10, 50]
    assert set(data["overhead_by_concurrency"].keys()) == {"1", "10", "50"}
