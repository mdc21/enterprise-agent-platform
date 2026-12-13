"""Comprehensive tests for Phase 4 Wave A: Contracts, Registry, Packaging & Tiered CI.

Covers:
- A1: Dynamic AgentRegistry discovery, zero-edit 3rd agent onboarding across FastAPI,
      `agentctl`, and CI discovery (`POST /api/agents/{agent_id}/run`).
- A2: Formal `typing.Protocol` contracts (`AgentTurnCallback`, `OfflineAgentExecutor`,
      `JobQueue`), async `EnvironmentAdapter` with side-effect-free `capture_state`,
      async `TraceStore`, shared contract kit on BOTH reference agents, and online-path
      store-outage resilience (Design Decision #6).
- A3: Tiered CI checks (`bundle-immutability`, `protected-files-check`, `discover-affected-agents`),
      deterministic LLM cassettes + cost cap, `agentctl ci-gate --tier t1`, reusable workflow
      safety checks (zero `pull_request_target`).
- A4: `schema_version: "1.0"` on `ExecutionBundle` & `AgentManifest`, migration helpers,
      and Level 1 `ShadowAuditor` for external repos.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agents.it_crm_agent.config import load_it_crm_bundle
from agents.it_crm_agent.mock_api_adapter import ITCRMMockAPIAdapter
from agents.rag_km_agent.config import load_agent_bundle
from agents.rag_km_agent.embeddings import LocalHashEmbeddingProvider
from agents.rag_km_agent.local_rag import RAGSnapshotAdapter
from eval_framework.adapters.base import EnvironmentAdapter, SyncEnvironmentAdapterShim
from eval_framework.agentctl import main as agentctl_main
from eval_framework.auth import TokenVerifier, issue_hs256_token
from eval_framework.cassettes import CassetteMissError, CassetteStore
from eval_framework.contract_kit import (
    verify_agent_turn_callback_contract,
    verify_environment_adapter_contract,
    verify_job_queue_contract,
    verify_trace_store_contract,
)
from eval_framework.contracts import InProcessJobQueue
from eval_framework.fixer_tools import FixerToolRegistry
from eval_framework.llm_gateway import LLMCallResponse, LLMGateway
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.registry import AgentPlugin, AgentRegistry
from eval_framework.schemas import (
    AgentBundle,
    AgentManifest,
    ExecutionBundle,
    ModelRoutingConfig,
    ProtectedPolicyBundle,
    UserContext,
    VerifierResult,
    VerifierSpec,
    migrate_execution_bundle_dict,
    migrate_manifest_dict,
)
from eval_framework.shadow import ShadowAuditor
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import Verifier, VerifierEngine, VerifierRegistry
from eval_framework.version_registry import ActiveAliasConfig, VersionRegistry
from interface.api import create_app
from scripts.ci_checks import (
    check_bundle_immutability,
    detect_protected_file_changes,
    discover_affected_agents,
)

SECRET = "phase4-wave-a-secret-key-32bytes"


# ---------------------------------------------------------------------------
# A2: Formal Contracts, Async Lifecycle, Shared Contract Kit & Outage Safety
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_shared_contract_kit_passes_for_both_reference_agents_and_store(tmp_path: Path):
    """Wave A2: Both reference adapters, SQLiteTraceStore, JobQueue & callbacks pass shared kit."""
    await verify_environment_adapter_contract(
        lambda: RAGSnapshotAdapter(embedding_provider=LocalHashEmbeddingProvider(dimension=128))
    )
    await verify_environment_adapter_contract(lambda: ITCRMMockAPIAdapter())

    # Sync shim wraps any legacy sync adapter transparently
    await verify_environment_adapter_contract(
        lambda: SyncEnvironmentAdapterShim(ITCRMMockAPIAdapter())
    )

    store = SQLiteTraceStore(tmp_path / "contract_store")
    await verify_trace_store_contract(store, tmp_path)

    seen_jobs: list[tuple[str, str]] = []

    async def _job_handler(job_type: str, ref_id: str, meta: dict[str, Any]) -> None:
        seen_jobs.append((job_type, ref_id))

    queue = InProcessJobQueue(_job_handler)
    await verify_job_queue_contract(queue)
    assert seen_jobs == [("async_grade", "trace-contract-1")]

    async def _sample_callback(task_input: str, feedback: str | None, attempt: int) -> ExecutionBundle:
        return ExecutionBundle(
            agent_id="contract_agent",
            agent_version="v1",
            task_input=task_input,
            output="ok",
        )

    await verify_agent_turn_callback_contract(_sample_callback)


@pytest.mark.asyncio
async def test_online_path_survives_trace_store_outage_with_degraded_assurance(tmp_path: Path):
    """Design Decision #6: A TraceStore outage MUST NOT fail a user request on the online path."""

    class ExplodingTraceStore(SQLiteTraceStore):
        def save_trace(self, bundle: ExecutionBundle, *, redact_pii: bool | None = None) -> str:
            raise OSError("Simulated Postgres/SQLite disk outage")

    bundle = load_agent_bundle("v1")

    class PassDet(Verifier):
        verifier_id = "citation_validity"
        kind = "deterministic"

        async def evaluate(self, eb: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            return VerifierResult(verifier_id="citation_validity", score=1.0, passed=True, explanation="ok")

    # Strip LLM verifier so only deterministic verifier runs offline
    det_only_spec = [v for v in bundle.verifiers if v.verifier_id == "citation_validity"]
    lean_bundle = bundle.model_copy(
        update={
            "verifiers": det_only_spec,
            "protected_policy": bundle.protected_policy.model_copy(update={"verifiers": det_only_spec}),
        }
    )

    reg = VerifierRegistry()
    reg.register(PassDet())
    broken_store = ExplodingTraceStore(tmp_path / "broken_store")
    gate = OnlineGateMiddleware(VerifierEngine(reg, trace_store=broken_store), broken_store)

    async def _turn(q: str, fb: str | None, attempt: int) -> ExecutionBundle:
        return ExecutionBundle(
            agent_id="rag_km_agent",
            agent_version="v1",
            environment="production",
            task_input=q,
            output="Stipend is $750 [HR-REMOTE-2026-v3].",
        )

    outcome = await gate.execute_with_gates(
        task_input="What is the home office stipend?",
        agent_bundle=lean_bundle,
        run_agent=_turn,
        schedule_async_grading=False,
    )
    assert outcome.delivered_output == "Stipend is $750 [HR-REMOTE-2026-v3]."
    assert outcome.fallback_triggered is False
    assert outcome.bundle.assurance_level == "degraded"
    assert "store_write_failed" in outcome.bundle.degraded_reasons


# ---------------------------------------------------------------------------
# A1: Agent Registry, Third-Agent Zero-Edit Proof, Generic API & agentctl
# ---------------------------------------------------------------------------


class _ThirdAgentAdapter(EnvironmentAdapter):
    def setup(self, task_seed: dict[str, Any]) -> None:
        self._state = {"reconciled": True, "seed": task_seed}

    def get_tools(self) -> dict[str, Any]:
        return {"check_ledger": lambda invoice_id: {"invoice_id": invoice_id, "balanced": True}}

    def capture_state(self) -> dict[str, Any]:
        return dict(self._state)

    def teardown(self) -> None:
        self._state = {}


class _ThirdAgentVerifier(Verifier):
    verifier_id = "ledger_check"
    kind = "deterministic"

    async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
        ok = "balanced" in bundle.output.lower()
        return VerifierResult(
            verifier_id="ledger_check",
            score=1.0 if ok else 0.0,
            passed=ok,
            explanation="Ledger balance verified." if ok else "Missing ledger balance.",
        )


def _build_third_agent_plugin(root: Path) -> AgentPlugin:
    agent_dir = root / "agents" / "finance_recon_agent"
    ds_dir = agent_dir / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "train.jsonl").write_text(
        json.dumps({"id": "fin_1", "query": "Check ledger INV-1"}) + "\n", encoding="utf-8"
    )
    (ds_dir / "val.jsonl").write_text(
        json.dumps({"id": "fin_v1", "query": "Check ledger INV-2"}) + "\n", encoding="utf-8"
    )

    spec = VerifierSpec(
        verifier_id="ledger_check",
        mode="pre_delivery",
        kind="deterministic",
        weight=1.0,
        threshold=0.80,
    )
    bundle = AgentBundle(
        manifest=AgentManifest(
            agent_id="finance_recon_agent",
            version="v1",
            description="Third domain agent proving zero-edit onboarding.",
            model_routing=ModelRoutingConfig(
                generator_model="mock/fin_gen",
                fast_judge_model="mock/fin_judge",
                cross_model_judge_model="mock/fin_judge",
                fixer_model="mock/fin_fixer",
            ),
        ),
        verifiers=[spec],
        protected_policy=ProtectedPolicyBundle(verifiers=[spec]),
    )
    bundle.save_to_dir(agent_dir / "versions" / "v1")
    VersionRegistry(agent_dir).write_active_config(
        ActiveAliasConfig(agent_id="finance_recon_agent", active_version="v1")
    )

    def _load(version: str = "active", versions_dir: Path | None = None) -> AgentBundle:
        vdir = versions_dir or (agent_dir / "versions")
        return VersionRegistry(vdir.parent).load_version(version)

    def _build_verifiers(gw: LLMGateway, b: AgentBundle) -> VerifierRegistry:
        vr = VerifierRegistry()
        vr.register(_ThirdAgentVerifier())
        return vr

    def _offline_exec(gw: LLMGateway, gate: OnlineGateMiddleware | None):
        async def _exec(ab: AgentBundle, task, tools):
            tools["check_ledger"]("INV-1")
            return ExecutionBundle(
                agent_id="finance_recon_agent",
                agent_version=ab.manifest.version,
                task_input=task.query,
                output="Ledger INV-1 is balanced.",
                latency_ms=25.0,
            )

        return _exec

    def _online_runner(ab: AgentBundle, gw: LLMGateway, gate: OnlineGateMiddleware, u_ctx: UserContext, params: dict):
        async def _turn(q: str, fb: str | None, attempt: int) -> ExecutionBundle:
            return ExecutionBundle(
                agent_id="finance_recon_agent",
                agent_version=ab.manifest.version,
                environment="production",
                task_input=q,
                user_context=u_ctx,
                output=f"Ledger balanced for query: {q}",
                latency_ms=15.0,
            )

        return _turn

    return AgentPlugin(
        agent_id="finance_recon_agent",
        agent_dir=agent_dir,
        datasets_dir=ds_dir,
        description="Third domain agent proving zero-edit onboarding.",
        load_bundle=_load,
        create_adapter=lambda b, backend=None: _ThirdAgentAdapter(),
        create_offline_executor=_offline_exec,
        create_online_runner=_online_runner,
        build_verifier_registry=_build_verifiers,
        build_fixer_registry=lambda: FixerToolRegistry(),
    )


def test_third_agent_works_across_api_agentctl_and_ci_without_core_edits(tmp_path: Path, capsys):
    """Wave A1 Done Criterion: 3rd agent onboarded with ZERO edits to interface/, agentctl, or CI."""
    registry = AgentRegistry()
    assert {"rag_km_agent", "it_crm_agent"}.issubset(set(registry.list_ids()))

    third_plugin = _build_third_agent_plugin(tmp_path)
    registry.register(third_plugin)
    assert "finance_recon_agent" in registry.list_ids()

    # 1. Generic FastAPI routes work automatically for the 3rd agent
    store = SQLiteTraceStore(tmp_path / "store")
    app = create_app(
        trace_store=store,
        agent_registry=registry,
        token_verifier=TokenVerifier(hs256_secret=SECRET),
    )
    client = TestClient(app)
    hdr = {"Authorization": f"Bearer {issue_hs256_token(sub='fin_ops', roles=['internal', 'reviewer'], secret=SECRET)}"}

    agents_list = client.get("/api/agents", headers=hdr).json()["agents"]
    assert any(a["agent_id"] == "finance_recon_agent" for a in agents_list)

    run_res = client.post(
        "/api/agents/finance_recon_agent/run",
        headers=hdr,
        json={"query": "Reconcile INV-42", "await_async_grading": True},
    )
    assert run_res.status_code == 200
    body = run_res.json()
    assert body["agent_id"] == "finance_recon_agent"
    assert "balanced" in body["output"].lower()
    assert body["evaluation"]["cumulative_reward"] == 1.0

    ver_res = client.get("/api/agents/finance_recon_agent/versions", headers=hdr)
    assert ver_res.status_code == 200
    assert ver_res.json()["active_version"] == "v1"

    # 2. `agentctl` CLI discovers and runs T1 CI gate for the 3rd agent
    rc_list = agentctl_main(["--store-dir", str(tmp_path / "store"), "list-agents"], registry=registry)
    assert rc_list == 0
    list_out = json.loads(capsys.readouterr().out)
    assert any(a["agent_id"] == "finance_recon_agent" for a in list_out["agents"])

    verdict_md = tmp_path / "fin_verdict.md"
    rc_ci = agentctl_main(
        [
            "--store-dir",
            str(tmp_path / "store"),
            "ci-gate",
            "finance_recon_agent",
            "--tier",
            "t1",
            "--limit",
            "1",
            "--output-md",
            str(verdict_md),
        ],
        registry=registry,
    )
    assert rc_ci == 0
    assert verdict_md.exists() and "PROMOTE" in verdict_md.read_text(encoding="utf-8")

    # 3. CI affected-agent discovery automatically picks up the 3rd agent
    affected = discover_affected_agents(
        [("M", "agents/finance_recon_agent/prompts/system.md")],
        registry=registry,
    )
    assert affected == ["finance_recon_agent"]


# ---------------------------------------------------------------------------
# A3: Cassettes, Cost Cap, Bundle Immutability, Protected Files & Workflows
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_llm_cassettes_record_replay_and_cost_cap(tmp_path: Path):
    """Wave A3: CassetteStore records & deterministically replays LLM responses; cost cap enforces ceiling."""
    calls = {"n": 0}

    def _mock_live(model_spec: str, sys_p: str, usr_p: str, json_mode: bool) -> LLMCallResponse:
        calls["n"] += 1
        return LLMCallResponse(
            text='{"score": 1.0, "explanation": "recorded"}',
            model_spec=model_spec,
            provider="mock",
            model_family="mock_c",
            cost_usd=0.05,
        )

    c_dir = tmp_path / "cassettes"
    gw_rec = LLMGateway(
        mock_handler=_mock_live,
        cassette_store=CassetteStore(c_dir, mode="record"),
    )
    r1 = await gw_rec.acomplete(
        model_spec="mock/c1", system_prompt="sys", user_prompt="hello", json_mode=True
    )
    assert calls["n"] == 1 and "recorded" in r1.text

    # Strict replay hits disk cassette WITHOUT calling mock_handler
    gw_rep = LLMGateway(
        mock_handler=_mock_live,
        cassette_store=CassetteStore(c_dir, mode="replay"),
    )
    r2 = await gw_rep.acomplete(
        model_spec="mock/c1", system_prompt="sys", user_prompt="hello", json_mode=True
    )
    assert calls["n"] == 1  # Zero upstream calls!
    assert r2.raw_metadata.get("cassette_hit") is True

    # Missing prompt raises CassetteMissError in strict replay mode
    with pytest.raises(CassetteMissError):
        await gw_rep.acomplete(
            model_spec="mock/c1", system_prompt="sys", user_prompt="uncached", json_mode=True
        )

    # Cost cap stops runaway T2 live spend
    gw_cap = LLMGateway(mock_handler=_mock_live, cost_cap_usd=0.04)
    await gw_cap.acomplete(model_spec="mock/c1", system_prompt="s", user_prompt="1")
    with pytest.raises(RuntimeError, match="cost cap exceeded"):
        await gw_cap.acomplete(model_spec="mock/c1", system_prompt="s", user_prompt="2")


def test_ci_immutability_protected_files_and_workflow_safety():
    """Wave A3: Immutability blocks edits to vN/, protected-files detected, workflows safe."""
    # Modifying existing v1 file is forbidden; adding new v2 file is allowed
    assert check_bundle_immutability([("A", "agents/rag_km_agent/versions/v2/manifest.yaml")]) == []
    violations = check_bundle_immutability([("M", "agents/rag_km_agent/versions/v1/manifest.yaml")])
    assert len(violations) == 1

    protected = detect_protected_file_changes(
        [
            ("M", "agents/rag_km_agent/versions/v1/policy/verifiers.yaml"),
            ("M", "agents/rag_km_agent/active.yaml"),
            ("M", "README.md"),
        ]
    )
    assert protected == [
        "agents/rag_km_agent/active.yaml",
        "agents/rag_km_agent/versions/v1/policy/verifiers.yaml",
    ]

    # Verify workflow safety invariants via parsed YAML triggers (never pull_request_target)
    import yaml

    reusable_text = Path(".github/workflows/eval_gate_reusable.yml").read_text(encoding="utf-8")
    reusable_yaml = yaml.safe_load(reusable_text)
    triggers = reusable_yaml.get(True) or reusable_yaml.get("on") or {}
    assert "workflow_call" in triggers
    assert "pull_request_target" not in triggers
    assert "head.repo.full_name == github.repository" in reusable_text
    assert Path(".github/CODEOWNERS").exists()
    assert Path(".github/workflows/nightly_health.yml").exists()


# ---------------------------------------------------------------------------
# A4: Schema Versioning, Migration & External Level 1 Shadow Auditing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_schema_version_migration_and_level1_shadow_auditor(tmp_path: Path):
    """Wave A4: schema_version='1.0' enforced, legacy dicts migrate, Level 1 ShadowAuditor works."""
    rag_v1 = load_agent_bundle("v1")
    crm_v1 = load_it_crm_bundle("v1")
    assert rag_v1.manifest.schema_version == "1.0"
    assert crm_v1.manifest.schema_version == "1.0"

    # Legacy dict without schema_version upgrades cleanly to 1.0
    assert migrate_manifest_dict({"agent_id": "x"})["schema_version"] == "1.0"
    assert migrate_execution_bundle_dict({"agent_id": "x"})["schema_version"] == "1.0"

    # Unsupported future major version is rejected clearly
    with pytest.raises(ValueError, match="Unsupported schema_version"):
        ExecutionBundle(schema_version="9.0", agent_id="x", agent_version="v1", task_input="q")

    # External repo Level 1 Shadow Auditing works with zero AgentBundle files!
    class LengthVerifier(Verifier):
        verifier_id = "non_empty"
        kind = "deterministic"

        async def evaluate(self, eb: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            ok = len(eb.output.strip()) >= 10
            return VerifierResult(
                verifier_id="non_empty",
                score=1.0 if ok else 0.0,
                passed=ok,
                explanation="Sufficient answer." if ok else "Empty/short answer.",
            )

    auditor = ShadowAuditor(
        agent_id="external_support_bot",
        store_dir=tmp_path / "ext_store",
        verifiers=[
            (
                LengthVerifier(),
                VerifierSpec(
                    verifier_id="non_empty",
                    mode="async_post",
                    kind="deterministic",
                    weight=1.0,
                    threshold=0.8,
                ),
            )
        ],
    )
    trace, ev = await auditor.record_and_audit(
        task_input="User bob@external.com asked: short?",
        output="no",
        user_id="ext_u1",
        roles=["customer"],
    )
    assert trace.schema_version == "1.0"
    assert ev.cumulative_reward == 0.0
    # PII redacted + captured into regression queue + valid hash chain
    stored = await auditor.store.aget_trace(trace.trace_id)
    assert stored is not None and "[REDACTED_EMAIL]" in stored.task_input
    regs = await auditor.store.alist_regression_candidates()
    assert len(regs) == 1
    assert (await auditor.store.averify_audit_chain()).valid is True
