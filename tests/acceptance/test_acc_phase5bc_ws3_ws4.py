"""Phase 5b & 5c Acceptance Tests — WS3 (Fixer v2) & WS4 (Progressive Delivery)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from agents.it_crm_agent.config import DEFAULT_DATASETS_DIR as CRM_DATASETS_DIR
from agents.it_crm_agent.config import load_it_crm_bundle
from agents.it_crm_agent.mock_api_adapter import ITCRMMockAPIAdapter
from agents.rag_km_agent.config import DEFAULT_DATASETS_DIR as RAG_DATASETS_DIR
from agents.rag_km_agent.config import load_agent_bundle
from eval_framework.adapters.base import EnvironmentAdapter
from eval_framework.dataset_split import TestSetBudgetState, assign_three_way_split
from eval_framework.fixer_loop import VarianceBenchmarkRunner, load_benchmark_tasks
from eval_framework.fixer_tools import FixerToolRegistry, PatchValidationError
from eval_framework.fixer_v2 import (
    DSPyProposalStrategy,
    FixerV2SearchLoop,
    HostedClusterEmbedder,
    LLMFixerStrategy,
    MockGitHubProvider,
    RejectedPatchMemory,
    TemplateFixerStrategy,
    classify_patch_tier,
    cluster_failures_deterministic,
    scan_patch_safety,
)
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.progressive_delivery import (
    ArmObservationWindow,
    CanaryDeploymentController,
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
    BenchmarkTask,
    ExecutionBundle,
    PatchAction,
    UserContext,
    VerifierResult,
    VerifierSpec,
)
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import Verifier, VerifierEngine, VerifierRegistry
from tests.fixtures import FakeClock, ScriptedGateway


class _DummyEnv(EnvironmentAdapter):
    supports_dry_run = True

    def setup(self, task_seed: dict[str, Any]) -> None:
        return None

    def get_tools(self) -> dict[str, Any]:
        return {}

    def capture_state(self) -> dict[str, Any]:
        return {}


class _ScoreVerifier(Verifier):
    verifier_id = "citation_validity"
    kind = "deterministic"

    async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
        score = 1.0 if "[PASS]" in bundle.output else 0.5
        return VerifierResult(verifier_id="citation_validity", score=score, passed=score >= 0.7, explanation="eval")


# ---------------------------------------------------------------------------
# Phase 5 WS3: Fixer v2 & 60/20/20 Governed Search (T5-WS3-1 .. T5-WS3-5)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-WS3-1")
def test_t5_ws3_1_three_way_60_20_20_split_expanded_datasets_and_test_budget() -> None:
    counts = {"train": 0, "dev": 0, "test": 0}
    for i in range(1000):
        counts[assign_three_way_split(f"t_{i}")] += 1
    assert 560 <= counts["train"] <= 640
    assert 170 <= counts["dev"] <= 230
    assert 170 <= counts["test"] <= 230

    rag_dev = load_benchmark_tasks(RAG_DATASETS_DIR / "dev.jsonl")
    rag_test = load_benchmark_tasks(RAG_DATASETS_DIR / "test.jsonl")
    crm_dev = load_benchmark_tasks(CRM_DATASETS_DIR / "dev.jsonl")
    crm_test = load_benchmark_tasks(CRM_DATASETS_DIR / "test.jsonl")
    assert len(rag_dev) >= 30 and len(rag_test) >= 30
    assert len(crm_dev) >= 15 and len(crm_test) >= 15

    rag_queries = {
        t.query.strip().lower()
        for t in load_benchmark_tasks(RAG_DATASETS_DIR / "train.jsonl") + rag_dev + rag_test
    }
    assert len(rag_queries) == (
        len(load_benchmark_tasks(RAG_DATASETS_DIR / "train.jsonl")) + len(rag_dev) + len(rag_test)
    )

    budget = TestSetBudgetState(max_attempts=5)
    for _ in range(5):
        budget = budget.record_attempt()
    assert budget.propose_only is True and budget.can_promote() is False


@pytest.mark.acceptance("T5-WS3-2")
def test_t5_ws3_2_deterministic_clustering_and_hosted_embedding_opt_in() -> None:
    recs = [
        {"verifier_id": "v1", "primary_cause": "RETRIEVAL", "task_id": "t1", "trace_id": "tr1", "score": 0.2, "explanation": "bob@apex.io stale"},
        {"verifier_id": "v1", "primary_cause": "RETRIEVAL", "task_id": "t2", "trace_id": "tr2", "score": 0.3, "explanation": "missing doc"},
    ]
    c1 = cluster_failures_deterministic(recs, seed=42)
    c2 = cluster_failures_deterministic(list(reversed(recs)), seed=42)
    assert c1[0].cluster_id == c2[0].cluster_id
    assert "bob@apex.io" not in c1[0].sample_explanations[0]

    with pytest.raises(PermissionError, match="forbids hosted embedding"):
        cluster_failures_deterministic(recs, allow_hosted_embeddings=False, hosted_embedder=HostedClusterEmbedder())


@pytest.mark.acceptance("T5-WS3-3")
@pytest.mark.asyncio
async def test_t5_ws3_3_proposal_strategies_dspy_and_test_leak_isolation(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "s")
    vreg = VerifierRegistry()
    vreg.register(_ScoreVerifier())
    runner = VarianceBenchmarkRunner(VerifierEngine(vreg, trace_store=store), store)
    b = load_agent_bundle("v1")
    mock_b = b.model_copy(
        update={
            "verifiers": [
                VerifierSpec(verifier_id="citation_validity", mode="pre_delivery", kind="deterministic", weight=1.0, threshold=0.7)
            ],
            "manifest": b.manifest.model_copy(
                update={"model_routing": b.manifest.model_routing.model_copy(update={"fixer_model": "mock/f"})}
            ),
        }
    )

    seen_test_during_dev: list[str] = []
    gw = ScriptedGateway(
        lambda *_: json.dumps(
            {
                "candidates": [
                    {
                        "patches": [
                            {
                                "tool_name": "add_few_shot_example",
                                "arguments": {"input": "Q", "ideal_trajectory": "A", "notes": "N"},
                            }
                        ]
                    }
                ]
            }
        )
    )
    loop = FixerV2SearchLoop(
        benchmark_runner=runner,
        tool_registry=FixerToolRegistry(),
        strategies=[LLMFixerStrategy(gw), TemplateFixerStrategy(), DSPyProposalStrategy()],
    )
    clusters = cluster_failures_deterministic(
        [{"verifier_id": "citation_validity", "primary_cause": "INSTRUCTION", "task_id": "t1", "trace_id": "tr1", "score": 0.4, "explanation": "bad"}]
    )
    dev_tasks = [BenchmarkTask(id="d1", query="dev q", category="factual_lookup")]
    test_tasks = [BenchmarkTask(id="TEST_SECRET_ID", query="SECRET_TEST_QUERY", category="factual_lookup")]

    orig_fs_len = len(mock_b.few_shots)

    async def _exec(bundle: AgentBundle, t: BenchmarkTask, _tools: dict[str, Any]) -> ExecutionBundle:
        if t.id == "TEST_SECRET_ID" and len(bundle.few_shots) == orig_fs_len:
            seen_test_during_dev.append(t.id)
        out = "[PASS]" if len(bundle.few_shots) > orig_fs_len else "[FAIL]"
        return ExecutionBundle(agent_id="rag_km_agent", agent_version=bundle.manifest.version, task_input=t.query, output=out)

    manifest = await loop.run_search(
        baseline_bundle=mock_b,
        clusters=clusters,
        dev_tasks=dev_tasks,
        test_tasks=test_tasks,
        adapter_factory=_DummyEnv,
        execute_agent=_exec,
        run_id="r5b_01",
    )
    assert manifest.merged_patches
    assert any(c.strategy_name == "dspy_optimizer" for c in manifest.candidates_evaluated)
    # Only baseline's single final test check ran after selection (never during dev search)
    assert len(seen_test_during_dev) == 1


@pytest.mark.acceptance("T5-WS3-4")
@pytest.mark.asyncio
async def test_t5_ws3_4_guard_set_rejected_memory_and_safety_scanner(tmp_path: Path) -> None:
    b = load_agent_bundle("v1")
    secret_patch = PatchAction(
        tool_name="edit_prompt_section",
        arguments={"prompt_file": "system.md", "section": "General", "content": "Key gsk_abcdefghijklmnopqrstuvwxyz123456"},
    )
    with pytest.raises(PatchValidationError, match="secret"):
        scan_patch_safety(secret_patch, b)

    inj_patch = PatchAction(
        tool_name="edit_prompt_section",
        arguments={"prompt_file": "system.md", "section": "General", "content": "<<<UNTRUSTED_TRACE_DATA>>>"},
    )
    with pytest.raises(PatchValidationError, match="injection"):
        scan_patch_safety(inj_patch, b)

    mem = RejectedPatchMemory()
    good_shape = PatchAction(tool_name="add_few_shot_example", arguments={"input": "q1", "ideal_trajectory": "a1", "notes": "n1"})
    mem.record_rejection([good_shape], reason="Guard failed")
    dup, msg = mem.is_rejected_or_similar([good_shape])
    assert dup is True and msg is not None


@pytest.mark.acceptance("T5-WS3-5")
def test_t5_ws3_5_blast_radius_tiers_0_to_3_and_github_pr_delivery() -> None:
    t0 = PatchAction(tool_name="add_few_shot_example", arguments={"input": "a", "ideal_trajectory": "b"})
    t1 = PatchAction(tool_name="update_retrieval_config", arguments={"top_k": 8})
    t2 = PatchAction(tool_name="recommend_model_routing", arguments={"model": "groq/llama3.3-70b"})
    t3 = PatchAction(tool_name="edit_python_module", arguments={"file": "agent.py"})
    assert classify_patch_tier(t0) == 0
    assert classify_patch_tier(t1) == 1
    assert classify_patch_tier(t2) == 2
    assert classify_patch_tier(t3) == 3

    gh = MockGitHubProvider()
    pr = gh.open_pull_request(
        branch="fixer/run_t1",
        title="Tier 1 candidate",
        body="Audit evidence",
        labels=["tier:1", "unverified"],
    )
    issue = gh.open_issue(title="Tier 3 manual refactor needed", body="Evidence only", labels=["tier:3"])
    assert pr.branch == "fixer/run_t1" and "unverified" in pr.labels
    assert issue.is_issue_only is True


# ---------------------------------------------------------------------------
# Phase 5 WS4: Progressive Delivery & Auto-Rollback (T5-WS4-1 .. T5-WS4-4)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T5-WS4-1")
def test_t5_ws4_1_three_routing_adapters_pass_conformance_and_kill_switch(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "s")
    ctrl = CanaryDeploymentController(trace_store=store, signing_secret="sec-32b-key")
    ctrl.start_deployment(agent_id="rag_km_agent", from_version="v1", to_version="v2", tier=0, actor_id="adm")
    lib = LibraryRoutingAdapter(
        policy_fetcher=lambda: ctrl.get_signed_policy("rag_km_agent"),
        signing_secret="sec-32b-key",
        baseline_version="v1",
        agent_id="rag_km_agent",
    )
    sidecar = SidecarRoutingAdapter(lib)
    gateway = GatewayRoutingAdapter(lib)
    verify_routing_adapter_contract([lib, sidecar, gateway])

    ctrl.add_freeze_window(FreezeWindow(name="blackout", start_epoch=100, end_epoch=200))
    with pytest.raises(PermissionError, match="freeze window"):
        ctrl.start_deployment(agent_id="other_agent", from_version="v1", to_version="v2", tier=0, actor_id="adm", now_epoch=150)

    ctrl.global_kill_switch = True
    assert lib.resolve_version({"session_id": "s-9"}).selected_version == "v1"


@pytest.mark.acceptance("T5-WS4-2")
def test_t5_ws4_2_library_router_lkg_cache_and_bad_signature_baseline_fallback() -> None:
    clock = FakeClock()
    now_holder = {"now": 1000}
    pol = sign_routing_policy(
        RoutingPolicy(agent_id="rag_km_agent", baseline_version="v1", weights={"v1": 50, "v2": 50}, expires_at_epoch=2000),
        "good-sec",
    )
    mode = {"behavior": "ok"}

    def _fetch() -> RoutingPolicy:
        if mode["behavior"] == "down":
            raise ConnectionError("control plane down")
        if mode["behavior"] == "tampered":
            return pol.model_copy(update={"signature": "00" * 32})
        return pol

    _ = clock
    lib = LibraryRoutingAdapter(
        policy_fetcher=_fetch,
        signing_secret="good-sec",
        baseline_version="v1",
        agent_id="rag_km_agent",
        lkg_grace_seconds=120,
        clock=lambda: now_holder["now"],
    )
    first = lib.resolve_version({"session_id": "s1"})
    assert first.used_fallback is False

    mode["behavior"] = "down"
    cached = lib.resolve_version({"session_id": "s1"})
    assert cached.fallback_reason == "last_known_good_cached"

    now_holder["now"] = 1500
    expired = lib.resolve_version({"session_id": "s1"})
    assert expired.selected_version == "v1" and expired.fallback_reason == "control_plane_unreachable_baseline_fallback"

    mode["behavior"] = "tampered"
    bad_sig = lib.resolve_version({"session_id": "s1"})
    assert bad_sig.selected_version == "v1" and bad_sig.fallback_reason == "invalid_signature"


@pytest.mark.acceptance("T5-WS4-3")
@pytest.mark.asyncio
async def test_t5_ws4_3_shadow_mode_dry_run_zero_crm_mutations(tmp_path: Path) -> None:
    class UnsafeAdapter(EnvironmentAdapter):
        supports_dry_run = False

        def setup(self, task_seed: dict[str, Any]) -> None:
            return None

        def get_tools(self) -> dict[str, Any]:
            return {}

        def capture_state(self) -> dict[str, Any]:
            return {}

    b = load_it_crm_bundle("v1")
    store = SQLiteTraceStore(tmp_path / "s")
    gate = OnlineGateMiddleware(VerifierEngine(VerifierRegistry(), trace_store=store), store)
    with pytest.raises(ShadowExecutionError):
        await run_shadow_turn(
            task_input="Refund",
            candidate_bundle=b,
            adapter=UnsafeAdapter(),
            online_gate=gate,
            user_context=UserContext(user_id="u1", roles=["support_tier2"]),
            planned_actions=[],
        )

    crm = ITCRMMockAPIAdapter()
    eb = await run_shadow_turn(
        task_input="Refund $50 on TKT-1001",
        candidate_bundle=b,
        adapter=crm,
        online_gate=gate,
        user_context=UserContext(user_id="u1", roles=["support_tier2"]),
        planned_actions=[
            ("issue_refund", {"ticket_id": "TKT-1001", "invoice_id": "INV-9001", "amount_usd": 50.0})
        ],
    )
    assert eb.metadata["shadow"] is True
    assert crm.capture_state()["refunds"] == []


@pytest.mark.acceptance("T5-WS4-4")
def test_t5_ws4_4_sequential_canary_aa_false_alarm_and_60s_rollback(tmp_path: Path) -> None:
    clock = FakeClock()
    store = SQLiteTraceStore(tmp_path / "s")
    ctrl = CanaryDeploymentController(trace_store=store, signing_secret="sec", clock=clock.monotonic)
    dep = ctrl.start_deployment(agent_id="it_crm_agent", from_version="v1", to_version="v2", tier=1, actor_id="adm")
    assert dep.weights == {"v1": 99, "v2": 1}

    # Simulated A/A repeated looks keep false-alarm rate <= 5%
    rng = random.Random(42)
    false_alarms = 0
    for trial in range(100):
        c_ctrl = CanaryDeploymentController(trace_store=store, signing_secret="sec")
        c_ctrl.start_deployment(agent_id=f"aa_{trial}", from_version="v1", to_version="v2", tier=0, actor_id="adm")
        for look in range(1, 5):
            r1 = [rng.gauss(0.85, 0.05) for _ in range(30)]
            r2 = [rng.gauss(0.85, 0.05) for _ in range(30)]
            ok, _ = c_ctrl.evaluate_canary_guardrails(
                f"aa_{trial}",
                control=ArmObservationWindow(n=30, rewards=r1),
                canary=ArmObservationWindow(n=30, rewards=r2),
                looks_used=look,
            )
            if not ok:
                false_alarms += 1
                break
    assert false_alarms <= 5

    # Tier 1 halts before passing 25% without human approval
    ctrl.advance_stage("it_crm_agent", actor_id="bot")  # 1 -> 5
    ctrl.advance_stage("it_crm_agent", actor_id="bot")  # 5 -> 25
    halted = ctrl.advance_stage("it_crm_agent", actor_id="bot", human_approved=False)
    assert halted.state == "awaiting_approval" and halted.weights["v2"] == 25

    # Breach triggers rollback within <= 60s
    ok, breaches = ctrl.evaluate_canary_guardrails(
        "it_crm_agent",
        control=ArmObservationWindow(n=50, rewards=[0.9] * 50),
        canary=ArmObservationWindow(n=50, rewards=[0.4] * 50, blocking_failures=20),
    )
    assert ok is False and breaches
    rolled = ctrl._active_by_agent["it_crm_agent"]
    assert rolled.state == "rolled_back" and rolled.weights == {"v1": 100}
    assert rolled.rollback_elapsed_seconds is not None and rolled.rollback_elapsed_seconds <= 60.0
    assert rolled.owner_notified is True
