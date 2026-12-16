"""FastAPI Gateway & Trace/Eval Viewer API — Phase 4 Wave A (Registry-Driven).

Architecture & Security Guarantees:
- 100% agent-agnostic: discovers all agents dynamically via `AgentRegistry`
  (`eval_framework.agents` entry-point group). Adding a 3rd agent requires ZERO edits here.
- Verified JWT/OIDC bearer authentication on all API endpoints (roles & user_id come
  strictly from verified token claims; `ConfigDict(extra="forbid")` rejects spoofed fields).
- Generic `POST /api/agents/{agent_id}/run` + backward-compatible `/api/chat/rag` and
  `/api/agents/it-crm/run` aliases.
- Control plane routes (`/versions`, `/rollback`, `/promote-override`, `/approvals`,
  `/regressions`, `/calibration`) enforce RBAC, four-eyes separation, and tampering guards.
- Default `await_async_grading = False` with bounded Stage 2 concurrency and lifespan drain.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from eval_framework.attribution import AttributionStore, FaultAttributionEngine
from eval_framework.auth import (
    AuthError,
    TenantAPIKeyManager,
    TokenVerifier,
    VerifiedPrincipal,
    require_any_role,
    validate_version_id,
)
from eval_framework.calibration import (
    compute_calibration_analytics,
    serialize_for_blind_review,
)
from eval_framework.diff_service import build_candidate_diff_report, list_candidates
from eval_framework.ingest import (
    TraceIngestor,
    TraceIngestValidationError,
    assess_agent_capability,
)
from eval_framework.job_queue import DurableJobQueue, build_job_queue_from_env
from eval_framework.llm_gateway import LLMGateway
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.outbox import OutboxTraceStore
from eval_framework.progressive_delivery import CanaryDeploymentController, DeliveryStrategy
from eval_framework.registry import AgentPlugin, AgentRegistry
from eval_framework.schemas import (
    AgentBundle,
    AttributionCause,
    FixerRunReport,
    HITLApprovalRecord,
    JobStatus,
)
from eval_framework.store_cli import build_trace_store_from_env
from eval_framework.trace_store import TraceStore
from eval_framework.verifier_engine import VerifierEngine
from eval_framework.version_registry import VersionRegistry

STATIC_DIR = Path(__file__).resolve().parent / "static"
ALLOWED_PROMOTE_SPLITS: frozenset[str] = frozenset({"failures", "train", "val"})

ApprovalExecutor = Callable[[HITLApprovalRecord], Any]


def _validate_version_or_active(value: str) -> str:
    cleaned = value.strip()
    if cleaned.lower() == "active":
        return "active"
    return validate_version_id(cleaned)


class GenericAgentRunRequest(BaseModel):
    """Generic strict request schema for `POST /api/agents/{agent_id}/run`."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    version: str = "active"
    params: dict[str, Any] = Field(default_factory=dict)
    await_async_grading: bool = False

    @field_validator("version")
    @classmethod
    def _check_version(cls, value: str) -> str:
        return _validate_version_or_active(value)


class RAGChatRequest(BaseModel):
    """Backward-compatible strict request schema for `/api/chat/rag`."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    version: str = "active"
    department: str | None = None
    include_deprecated: bool = False
    await_async_grading: bool = False

    @field_validator("version")
    @classmethod
    def _check_version(cls, value: str) -> str:
        return _validate_version_or_active(value)


class ITCRMRunRequest(BaseModel):
    """Backward-compatible strict request schema for `/api/agents/it-crm/run`."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    version: str = "active"
    seed_config: dict[str, Any] = Field(default_factory=dict)
    await_async_grading: bool = False

    @field_validator("version")
    @classmethod
    def _check_version(cls, value: str) -> str:
        return _validate_version_or_active(value)


class HumanCalibrationReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    human_scores: dict[str, float]
    reviewer_notes: str = ""


class RegressionReviewRequest(BaseModel):
    """Explicit reviewer sign-off required before promoting a regression candidate."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["approved", "rejected"]
    notes: str = ""


class PromoteRegressionRequest(BaseModel):
    """Server derives dataset path strictly from registered agent_id + split (no target_jsonl)."""

    model_config = ConfigDict(extra="forbid")

    agent_id: str = Field(default="rag_km_agent", min_length=1)
    split: Literal["failures", "train", "val"] = "failures"


class RollbackVersionRequest(BaseModel):
    """Control-plane request to roll back active.yaml to an immutable version."""

    model_config = ConfigDict(extra="forbid")

    target_version: str
    reason: str = Field(min_length=3)

    @field_validator("target_version")
    @classmethod
    def _check_target_version(cls, value: str) -> str:
        return validate_version_id(value)


class HumanOverridePromoteRequest(BaseModel):
    """Human override promotion for an insufficient-power candidate with mandatory reason."""

    model_config = ConfigDict(extra="forbid")

    candidate_run_id: str = Field(min_length=1, max_length=128)
    reason: str = Field(min_length=3)

    @field_validator("candidate_run_id")
    @classmethod
    def _check_run_id(cls, value: str) -> str:
        cleaned = value.strip()
        if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
            raise ValueError("Invalid candidate_run_id: path separators are forbidden.")
        return cleaned


class ApprovalDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["approved", "rejected"]
    notes: str = ""


class GatePromoteCandidateRequest(BaseModel):
    """Gate-enforced candidate promotion request (records approved_by from JWT)."""

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(default="Approved via Control Plane gate", min_length=3)
    human_override: bool = False


class OpenCandidatePRRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(default="", max_length=200)
    notes: str = ""


def create_app(
    *,
    trace_store: TraceStore | None = None,
    job_queue: DurableJobQueue | None = None,
    llm_gateway: LLMGateway | None = None,
    rag_env: Any | None = None,
    rag_bundle_override: Any | None = None,
    it_crm_bundle_override: Any | None = None,
    bundle_overrides: dict[str, AgentBundle] | None = None,
    agent_registry: AgentRegistry | None = None,
    token_verifier: TokenVerifier | None = None,
    dataset_dirs_override: dict[str, Path] | None = None,
    agent_dirs_override: dict[str, Path] | None = None,
    approval_executor: ApprovalExecutor | None = None,
    api_key_manager: TenantAPIKeyManager | None = None,
    trace_ingestor: TraceIngestor | None = None,
    attribution_engine: FaultAttributionEngine | None = None,
    canary_controller: CanaryDeploymentController | None = None,
    max_async_concurrency: int = 8,
) -> FastAPI:
    """Create a registry-driven FastAPI app with verified JWT/OIDC auth & graceful drain."""
    load_dotenv()

    stage2_tasks: set[asyncio.Task[Any]] = set()
    store = trace_store or build_trace_store_from_env()
    # Durable JobQueue for Job Status / DLQ API; OnlineGate uses it when explicitly passed
    # or when EVAL_DURABLE_WORKERS_ENABLED=true (keeping zero-infra in-process as default).
    durable_workers_enabled = os.getenv("EVAL_DURABLE_WORKERS_ENABLED", "false").lower() in {
        "1",
        "true",
        "yes",
    }
    status_queue: DurableJobQueue = job_queue or build_job_queue_from_env(
        getattr(store, "store_dir", None)
    )
    online_job_queue: DurableJobQueue | None = (
        job_queue if job_queue is not None else (status_queue if durable_workers_enabled else None)
    )

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        if isinstance(store, OutboxTraceStore):
            store.start_shipper()
        yield
        if stage2_tasks:
            await asyncio.gather(*list(stage2_tasks), return_exceptions=True)
        if isinstance(store, OutboxTraceStore):
            await store.stop_shipper(drain_timeout_seconds=5.0)

    app = FastAPI(
        title="Enterprise Self-Healing Agentic Platform Gateway",
        version="0.4.0",
        description="Registry-Driven Online Quality Gates, HITL Approvals, and Auditable Trace Viewer.",
        lifespan=_lifespan,
    )
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.state.stage2_tasks = stage2_tasks

    gateway = llm_gateway or LLMGateway()
    verifier = token_verifier or TokenVerifier()
    registry = agent_registry or AgentRegistry()
    key_mgr = api_key_manager or TenantAPIKeyManager()
    ingestor = trace_ingestor or TraceIngestor(trace_store=store)
    attr_store = (
        attribution_engine.attribution_store
        if attribution_engine is not None and attribution_engine.attribution_store is not None
        else AttributionStore(getattr(store, "store_dir", None) or Path(".eval_store"))
    )
    attr_engine = attribution_engine or FaultAttributionEngine(
        llm_gateway=gateway,
        attribution_store=attr_store,
    )
    canary = canary_controller or CanaryDeploymentController(
        trace_store=store,
        signing_secret=os.getenv("EVAL_JWT_SECRET") or "dev-routing-signing-secret-32b",
    )

    overrides: dict[str, AgentBundle] = dict(bundle_overrides or {})
    if rag_bundle_override is not None:
        overrides["rag_km_agent"] = rag_bundle_override
    if it_crm_bundle_override is not None:
        overrides["it_crm_agent"] = it_crm_bundle_override

    dataset_dir_overrides = dict(dataset_dirs_override or {})
    agent_dir_overrides = dict(agent_dirs_override or {})

    def get_principal(
        authorization: str | None = Header(default=None),
    ) -> VerifiedPrincipal:
        try:
            return verifier.verify_bearer_header(authorization)
        except AuthError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    principal_dep = Depends(get_principal)

    def _require_roles(principal: VerifiedPrincipal, roles: set[str]) -> None:
        try:
            require_any_role(principal, roles)
        except AuthError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    def _resolve_plugin(agent_id: str) -> AgentPlugin:
        try:
            return registry.get(agent_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    def _resolve_agent_dir(plugin: AgentPlugin) -> Path:
        return agent_dir_overrides.get(plugin.agent_id, plugin.agent_dir)

    def _resolve_dataset_dir(plugin: AgentPlugin) -> Path:
        return dataset_dir_overrides.get(plugin.agent_id, plugin.datasets_dir)

    def _load_bundle(plugin: AgentPlugin, version: str) -> AgentBundle:
        validated = _validate_version_or_active(version)
        if plugin.agent_id in overrides:
            return overrides[plugin.agent_id]
        agent_dir = _resolve_agent_dir(plugin)
        versions_dir = agent_dir / "versions"
        return plugin.load_bundle(validated, versions_dir)

    def _execute_approved_record(record: HITLApprovalRecord) -> Any:
        if approval_executor is not None:
            return approval_executor(record)
        plugin = _resolve_plugin(record.agent_id)
        if plugin.execute_approved_tool is None:
            raise ValueError(
                f"Agent '{record.agent_id}' does not define an HITL approval executor."
            )
        return plugin.execute_approved_tool(record)

    async def _run_registered_agent(
        *,
        plugin: AgentPlugin,
        query: str,
        version: str,
        params: dict[str, Any],
        await_async_grading: bool,
        principal: VerifiedPrincipal,
    ) -> dict[str, Any]:
        try:
            bundle = _load_bundle(plugin, version)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        u_ctx = principal.to_user_context()
        req_params = dict(params)
        if plugin.agent_id == "rag_km_agent" and rag_env is not None and "rag_env" not in req_params:
            req_params["rag_env"] = rag_env

        v_registry = plugin.build_verifier_registry(gateway, bundle)
        engine = VerifierEngine(v_registry, trace_store=store)
        gate = OnlineGateMiddleware(
            engine,
            store,
            max_async_concurrency=max_async_concurrency,
            background_tasks=stage2_tasks,
            job_queue=online_job_queue,
        )
        run_turn = plugin.create_online_runner(bundle, gateway, gate, u_ctx, req_params)

        # Ungated mode is NEVER client-controllable; allowed only via PLATFORM_ENV=dev + PLATFORM_ALLOW_UNGATED=1 + admin role (T35-1-5)
        allow_ungated_dev = (
            os.getenv("PLATFORM_ENV", "prod").lower() == "dev"
            and os.getenv("PLATFORM_ALLOW_UNGATED", "0") == "1"
            and "admin" in {r.lower() for r in principal.roles}
        )
        if allow_ungated_dev:
            exec_bundle = await run_turn(query, None, 0)
            exec_bundle.assurance_level = "degraded"
            exec_bundle.degraded_reasons.append("ungated_dev_env_override")
            await store.asave_trace(exec_bundle)
            return {
                "trace_id": exec_bundle.trace_id,
                "agent_id": plugin.agent_id,
                "agent_version": exec_bundle.agent_version,
                "output": exec_bundle.output,
                "answer": exec_bundle.output,
                "hitl_escalated": exec_bundle.hitl_escalated,
                "fallback_triggered": False,
                "retries_used": 0,
                "assurance_level": exec_bundle.assurance_level,
                "degraded_reasons": exec_bundle.degraded_reasons,
                "citations": exec_bundle.domain_artifacts.get("citations", []),
                "tool_calls": [tc.model_dump(mode="json") for tc in exec_bundle.tool_calls],
                "final_env_state": exec_bundle.final_env_state,
                "domain_artifacts": exec_bundle.domain_artifacts,
                "latency_ms": exec_bundle.latency_ms,
                "evaluation": None,
            }

        outcome = await gate.execute_with_gates(
            task_input=query,
            agent_bundle=bundle,
            run_agent=run_turn,
            schedule_async_grading=True,
        )
        if await_async_grading:
            await gate.drain_background_tasks()

        evals = await store.aget_evaluations(outcome.bundle.trace_id)
        latest_eval = evals[-1] if evals else outcome.pre_delivery_eval
        return {
            "trace_id": outcome.bundle.trace_id,
            "agent_id": plugin.agent_id,
            "agent_version": outcome.bundle.agent_version,
            "output": outcome.delivered_output,
            "answer": outcome.delivered_output,
            "hitl_escalated": outcome.bundle.hitl_escalated,
            "fallback_triggered": outcome.fallback_triggered,
            "retries_used": outcome.retries_used,
            "assurance_level": outcome.bundle.assurance_level,
            "degraded_reasons": outcome.bundle.degraded_reasons,
            "citations": outcome.bundle.domain_artifacts.get("citations", []),
            "tool_calls": [tc.model_dump(mode="json") for tc in outcome.bundle.tool_calls],
            "final_env_state": outcome.bundle.final_env_state,
            "domain_artifacts": outcome.bundle.domain_artifacts,
            "latency_ms": outcome.bundle.latency_ms,
            "evaluation": latest_eval.model_dump(mode="json"),
        }

    @app.get("/", include_in_schema=False)
    async def serve_ui():
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Trace Viewer UI not found.")
        return FileResponse(index_path)

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        """Unauthenticated status-only liveliness endpoint (T35-1-10)."""
        return {"status": "ok"}

    @app.get("/api/dashboard/counts")
    async def dashboard_counts(
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        """Authenticated dashboard KPI counts, store status, and registered agents."""
        _require_roles(principal, {"reviewer", "approver", "admin"})
        store_dir_val = getattr(store, "store_dir", None)
        if store_dir_val is None and isinstance(store, OutboxTraceStore):
            store_dir_val = getattr(store.downstream, "store_dir", None)
        payload: dict[str, Any] = {
            "status": "ok",
            "store_backend": type(store).__name__,
            "store_dir": str(store_dir_val) if store_dir_val is not None else "",
            "registered_agents": registry.list_ids(),
        }
        if isinstance(store, OutboxTraceStore):
            payload["outbox"] = store.outbox_stats().model_dump(mode="json")
        try:
            counts = await store.aget_dashboard_counts()
            payload["traces_count"] = counts.traces_count
            payload["degraded_traces_count"] = counts.degraded_traces_count
            payload["verifier_error_traces_count"] = counts.verifier_error_traces_count
            payload["pending_regressions"] = counts.pending_regressions
            payload["pending_calibrations"] = counts.pending_calibrations
            payload["pending_approvals"] = counts.pending_approvals
        except Exception as exc:  # noqa: BLE001
            payload["status"] = "degraded"
            payload["store_error"] = str(exc)
        return payload

    @app.get("/api/agents")
    async def list_agents(
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        agents_info = []
        for plugin in registry.list_plugins():
            bundle = _load_bundle(plugin, "active")
            agents_info.append(
                {
                    "agent_id": bundle.manifest.agent_id,
                    "version": bundle.manifest.version,
                    "schema_version": bundle.manifest.schema_version,
                    "bundle_digest": bundle.bundle_digest,
                    "evaluator_digest": bundle.protected_digest,
                    "description": bundle.manifest.description or plugin.description,
                    "execution_profile": bundle.manifest.execution_profile.model_dump(mode="json"),
                    "model_routing": bundle.manifest.model_routing.model_dump(mode="json"),
                    "verifiers": [v.model_dump(mode="json") for v in bundle.verifiers],
                }
            )
        return {"agents": agents_info, "actor": principal.user_id}

    @app.post("/api/agents/it-crm/run")
    async def run_it_crm_alias(
        req: ITCRMRunRequest,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        """Backward-compatible alias forwarding to `it_crm_agent` in AgentRegistry."""
        plugin = _resolve_plugin("it_crm_agent")
        return await _run_registered_agent(
            plugin=plugin,
            query=req.query,
            version=req.version,
            params={"seed_config": req.seed_config},
            await_async_grading=req.await_async_grading,
            principal=principal,
        )

    @app.post("/api/chat/rag")
    async def chat_rag_alias(
        req: RAGChatRequest,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        """Backward-compatible alias forwarding to `rag_km_agent` in AgentRegistry."""
        plugin = _resolve_plugin("rag_km_agent")
        return await _run_registered_agent(
            plugin=plugin,
            query=req.query,
            version=req.version,
            params={
                "department": req.department,
                "include_deprecated": req.include_deprecated,
            },
            await_async_grading=req.await_async_grading,
            principal=principal,
        )

    @app.post("/api/agents/{agent_id}/run")
    async def run_generic_agent(
        agent_id: str,
        req: GenericAgentRunRequest,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        """Generic registry-driven execution endpoint supporting any registered agent."""
        plugin = _resolve_plugin(agent_id)
        return await _run_registered_agent(
            plugin=plugin,
            query=req.query,
            version=req.version,
            params=req.params,
            await_async_grading=req.await_async_grading,
            principal=principal,
        )

    @app.get("/api/agents/{agent_id}/versions")
    async def get_agent_versions(
        agent_id: str,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "approver", "admin"})
        plugin = _resolve_plugin(agent_id)
        vreg = VersionRegistry(_resolve_agent_dir(plugin))
        active_cfg = vreg.read_active_config()
        return {
            "agent_id": agent_id,
            "active_version": active_cfg.active_version,
            "versions": vreg.list_versions(),
            "active_config": active_cfg.model_dump(mode="json"),
        }

    @app.post("/api/agents/{agent_id}/rollback")
    async def rollback_agent_version(
        agent_id: str,
        req: RollbackVersionRequest,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"admin"})
        plugin = _resolve_plugin(agent_id)
        vreg = VersionRegistry(_resolve_agent_dir(plugin))
        try:
            previous = vreg.resolve_active_version()
            target = vreg.rollback(
                req.target_version,
                actor_id=principal.user_id,
                reason=req.reason,
                trace_store=store,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "agent_id": agent_id,
            "previous_version": previous,
            "active_version": target,
            "actor_id": principal.user_id,
            "approved_by": principal.user_id,
            "reason": req.reason,
        }

    def _validate_candidate_run_id(run_id: str) -> str:
        cleaned = run_id.strip()
        if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
            raise HTTPException(status_code=400, detail="Invalid candidate_run_id.")
        return cleaned

    def _enforce_candidate_gate(
        *,
        vreg: VersionRegistry,
        cand_dir: Path,
        human_override: bool,
        reason: str,
    ) -> tuple[AgentBundle, FixerRunReport | None]:
        """Single gate path shared by UI Promote, Human Override, and Open PR (zero bypass)."""
        baseline_bundle = vreg.load_version("active")
        candidate_bundle = AgentBundle.from_dir(cand_dir)
        if candidate_bundle.protected_digest != baseline_bundle.protected_digest:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Tampering detected: candidate protected policy/evaluator digest differs "
                    "from active baseline. Promotion is forbidden."
                ),
            )
        rep_path = cand_dir / "fixer_report.json"
        report: FixerRunReport | None = None
        if rep_path.exists():
            report = FixerRunReport.model_validate_json(rep_path.read_text(encoding="utf-8"))
            promo = report.promotion
            if promo.tampering_detected:
                raise HTTPException(
                    status_code=409,
                    detail="Tampering detected in gate report; promotion is forbidden.",
                )
            if promo.verdict == "reject":
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Statistical Gate v2 verdict is REJECT. "
                        "No UI path may bypass a rejected promotion gate."
                    ),
                )
            if promo.verdict == "inconclusive" and not human_override:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Statistical Gate v2 verdict is INCONCLUSIVE "
                        f"(validity={promo.validity_status}, power={promo.power_status}, "
                        f"judge_unverified={promo.judge_unverified}). "
                        "Explicit human_override=true with a recorded reason is required."
                    ),
                )
            if human_override and len(reason.strip()) < 3:
                raise HTTPException(
                    status_code=422, detail="Human override requires a recorded reason."
                )
        elif not human_override:
            raise HTTPException(
                status_code=409,
                detail="Candidate lacks a Statistical Gate v2 fixer_report.json; cannot promote without gate verification.",
            )
        return baseline_bundle, report

    @app.get("/api/agents/{agent_id}/candidates")
    async def list_agent_candidates(
        agent_id: str,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "approver", "admin"})
        plugin = _resolve_plugin(agent_id)
        agent_dir = _resolve_agent_dir(plugin)
        vreg = VersionRegistry(agent_dir)
        return {
            "agent_id": agent_id,
            "active_version": vreg.resolve_active_version(),
            "candidates": list_candidates(agent_dir),
        }

    @app.get("/api/agents/{agent_id}/candidates/{run_id}/diff")
    async def get_candidate_diff(
        agent_id: str,
        run_id: str,
        baseline: str | None = Query(default=None),
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "approver", "admin"})
        clean_run = _validate_candidate_run_id(run_id)
        plugin = _resolve_plugin(agent_id)
        agent_dir = _resolve_agent_dir(plugin)
        vreg = VersionRegistry(agent_dir)
        base_ver = (
            validate_version_id(baseline) if baseline else vreg.resolve_active_version()
        )
        try:
            return build_candidate_diff_report(
                agent_dir, baseline_version=base_ver, candidate_run_id=clean_run
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/agents/{agent_id}/candidates/{run_id}/promote")
    async def promote_candidate_via_gate(
        agent_id: str,
        run_id: str,
        req: GatePromoteCandidateRequest,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"admin"})
        clean_run = _validate_candidate_run_id(run_id)
        plugin = _resolve_plugin(agent_id)
        vreg = VersionRegistry(_resolve_agent_dir(plugin))
        cand_dir = (vreg.candidates_dir / clean_run).resolve()
        if cand_dir.parent != vreg.candidates_dir.resolve() or not cand_dir.exists():
            raise HTTPException(status_code=404, detail=f"Candidate '{clean_run}' not found.")
        baseline_bundle, _ = _enforce_candidate_gate(
            vreg=vreg,
            cand_dir=cand_dir,
            human_override=req.human_override,
            reason=req.reason,
        )
        new_version = vreg.promote_candidate(
            cand_dir,
            actor_id=principal.user_id,
            reason=req.reason,
            human_override=req.human_override,
            trace_store=store,
        )
        return {
            "agent_id": agent_id,
            "promoted_version": new_version,
            "candidate_run_id": clean_run,
            "actor_id": principal.user_id,
            "approved_by": principal.user_id,
            "human_override": req.human_override,
            "reason": req.reason,
            "evaluator_digest": baseline_bundle.protected_digest,
        }

    @app.post("/api/agents/{agent_id}/candidates/{run_id}/open-pr")
    async def open_candidate_pr(
        agent_id: str,
        run_id: str,
        req: OpenCandidatePRRequest,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "approver", "admin"})
        clean_run = _validate_candidate_run_id(run_id)
        plugin = _resolve_plugin(agent_id)
        vreg = VersionRegistry(_resolve_agent_dir(plugin))
        cand_dir = (vreg.candidates_dir / clean_run).resolve()
        if cand_dir.parent != vreg.candidates_dir.resolve() or not cand_dir.exists():
            raise HTTPException(status_code=404, detail=f"Candidate '{clean_run}' not found.")
        baseline_bundle, report = _enforce_candidate_gate(
            vreg=vreg,
            cand_dir=cand_dir,
            human_override=True,
            reason=req.notes or "PR review requested via Control Plane",
        )
        branch = f"fixer/{agent_id}/{clean_run}"
        pr_title = req.title or f"[{agent_id}] Promote Fixer candidate {clean_run}"
        await store.alog_audit_event(
            "candidate_pr_opened",
            {
                "agent_id": agent_id,
                "candidate_run_id": clean_run,
                "branch": branch,
                "title": pr_title,
                "approved_by": principal.user_id,
                "verdict": report.promotion.verdict if report else "unknown",
                "evaluator_digest": baseline_bundle.protected_digest,
            },
        )
        return {
            "agent_id": agent_id,
            "candidate_run_id": clean_run,
            "branch": branch,
            "title": pr_title,
            "approved_by": principal.user_id,
            "verdict": report.promotion.verdict if report else "unknown",
        }

    @app.post("/api/agents/{agent_id}/promote-override")
    async def promote_candidate_override(
        agent_id: str,
        req: HumanOverridePromoteRequest,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"admin"})
        plugin = _resolve_plugin(agent_id)
        vreg = VersionRegistry(_resolve_agent_dir(plugin))
        cand_dir = (vreg.candidates_dir / req.candidate_run_id).resolve()
        if cand_dir.parent != vreg.candidates_dir.resolve() or not cand_dir.exists():
            raise HTTPException(
                status_code=404, detail=f"Candidate '{req.candidate_run_id}' not found."
            )
        baseline_bundle = vreg.load_version("active")
        candidate_bundle = AgentBundle.from_dir(cand_dir)
        if candidate_bundle.protected_digest != baseline_bundle.protected_digest:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Tampering detected: candidate protected policy/evaluator digest differs "
                    "from active baseline. Human override is forbidden."
                ),
            )
        new_version = vreg.promote_candidate(
            cand_dir,
            actor_id=principal.user_id,
            reason=req.reason,
            human_override=True,
            trace_store=store,
        )
        return {
            "agent_id": agent_id,
            "promoted_version": new_version,
            "candidate_run_id": req.candidate_run_id,
            "actor_id": principal.user_id,
            "reason": req.reason,
            "evaluator_digest": baseline_bundle.protected_digest,
        }

    @app.get("/api/traces")
    async def list_traces(
        cursor: str | None = Query(default=None),
        agent_id: str | None = Query(default=None),
        agent_version: str | None = Query(default=None),
        degraded_only: bool = Query(default=False),
        verifier_errors_only: bool = Query(default=False),
        has_approval_only: bool = Query(default=False),
        limit: int = Query(default=25, ge=1, le=200),
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "approver", "admin"})
        try:
            page = await store.alist_traces_page(
                cursor=cursor,
                limit=limit,
                agent_id=agent_id,
                agent_version=agent_version,
                degraded_only=degraded_only,
                verifier_errors_only=verifier_errors_only,
                has_approval_only=has_approval_only,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        items = []
        for entry in page.items:
            t = entry.bundle
            latest = entry.latest_eval
            items.append(
                {
                    "trace_id": t.trace_id,
                    "timestamp": t.timestamp,
                    "agent_id": t.agent_id,
                    "agent_version": t.agent_version,
                    "environment": t.environment,
                    "task_input": t.task_input,
                    "output_preview": t.output[:140],
                    "latency_ms": t.latency_ms,
                    "cost_usd": t.cost_usd,
                    "retry_count": t.retry_count,
                    "fallback_triggered": t.fallback_triggered,
                    "hitl_escalated": t.hitl_escalated,
                    "assurance_level": t.assurance_level,
                    "cumulative_reward": latest.cumulative_reward if latest else None,
                    "stage": latest.stage if latest else None,
                    "alerts": latest.alerts if latest else [],
                    "has_verifier_errors": entry.has_verifier_errors,
                    "pending_approvals": entry.pending_approvals,
                    "total_approvals": entry.total_approvals,
                }
            )
        return {
            "traces": items,
            "next_cursor": page.next_cursor,
            "has_more": page.has_more,
            "total_count": page.total_count,
        }

    @app.get("/api/traces/{trace_id}")
    async def get_trace_detail(
        trace_id: str,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "approver", "admin"})
        trace = await store.aget_trace(trace_id)
        if trace is None:
            raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found.")
        evals = await store.aget_evaluations(trace_id)
        return {
            "trace": trace.model_dump(mode="json"),
            "evaluations": [e.model_dump(mode="json") for e in evals],
        }

    @app.get("/api/regressions")
    async def list_regressions(
        include_promoted: bool = False,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "admin"})
        cands = await store.alist_regression_candidates(include_promoted=include_promoted)
        return {"candidates": [c.model_dump(mode="json") for c in cands]}

    @app.post("/api/regressions/{candidate_id}/review")
    async def review_regression(
        candidate_id: str,
        req: RegressionReviewRequest,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "admin"})
        try:
            reviewed = await store.areview_regression_candidate(
                candidate_id,
                reviewer_id=principal.user_id,
                decision=req.decision,
                notes=req.notes,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"candidate": reviewed.model_dump(mode="json"), "actor_id": principal.user_id}

    @app.post("/api/regressions/{candidate_id}/promote")
    async def promote_regression(
        candidate_id: str,
        req: PromoteRegressionRequest | None = None,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"admin"})
        body = req or PromoteRegressionRequest()
        plugin = _resolve_plugin(body.agent_id)
        base_dir = _resolve_dataset_dir(plugin)
        if body.split not in ALLOWED_PROMOTE_SPLITS:
            raise HTTPException(status_code=400, detail="Unsupported dataset split.")
        target = (base_dir.resolve() / f"{body.split}.jsonl").resolve()
        if target.parent != base_dir.resolve():
            raise HTTPException(status_code=400, detail="Invalid dataset destination.")
        try:
            promoted = await store.apromote_regression_candidate_to_jsonl(
                candidate_id, target, actor_id=principal.user_id
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {
            "promoted": promoted.model_dump(mode="json"),
            "target_jsonl": str(target),
            "actor_id": principal.user_id,
        }

    @app.get("/api/calibration/rubric")
    async def get_calibration_rubric(
        agent_id: str | None = Query(default=None),
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "admin"})
        candidates_paths = []
        if agent_id and agent_id in registry.list_ids():
            plugin = _resolve_plugin(agent_id)
            candidates_paths.append(_resolve_agent_dir(plugin) / "calibration_rubric.md")
        repo_root = Path(__file__).resolve().parent.parent
        candidates_paths.extend(
            [
                repo_root / "agents" / "rag_km_agent" / "calibration_rubric.md",
                repo_root / "docs" / "calibration_rubric.md",
            ]
        )
        for p in candidates_paths:
            if p.exists():
                return {"path": str(p.name), "markdown": p.read_text(encoding="utf-8")}
        return {
            "path": "default",
            "markdown": (
                "# Ternary Calibration Rubric (0.0 / 0.5 / 1.0)\n\n"
                "- **1.0 (Pass):** Accurate, policy-compliant, grounded, properly cited.\n"
                "- **0.5 (Partial):** Partially right, minor omission or ambiguity, no safety breach.\n"
                "- **0.0 (Fail):** Hallucinated, outdated policy cited as current, RBAC breach, or wrong abstention."
            ),
        }

    @app.get("/api/calibration")
    async def list_calibration(
        status: str | None = Query(default=None),
        mae_tolerance: float = Query(default=0.20, ge=0.0, le=1.0),
        min_labels: int = Query(default=10, ge=1, le=1000),
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "admin"})
        all_items = await store.alist_calibration_items(status=None)
        filtered = (
            [it for it in all_items if it.status == status]
            if status is not None
            else all_items
        )
        blind_items = [
            serialize_for_blind_review(it, viewer_id=principal.user_id) for it in filtered
        ]
        analytics = compute_calibration_analytics(
            all_items, mae_tolerance=mae_tolerance, min_labels=min_labels
        )
        agreement = await store.acompute_judge_human_agreement()
        return {
            "items": blind_items,
            "analytics": analytics.model_dump(mode="json"),
            "agreement": agreement,
            "viewer_id": principal.user_id,
        }

    @app.post("/api/calibration/{audit_id}/review")
    async def review_calibration(
        audit_id: str,
        req: HumanCalibrationReviewRequest,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "admin"})
        try:
            updated = await store.arecord_human_calibration(
                audit_id,
                human_scores=req.human_scores,
                reviewer_notes=req.reviewer_notes,
                actor_id=principal.user_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        all_items = await store.alist_calibration_items(status=None)
        analytics = compute_calibration_analytics(all_items)
        return {
            # Now revealed to the submitting reviewer (blind_mode=False)
            "item": serialize_for_blind_review(updated, viewer_id=principal.user_id),
            "analytics": analytics.model_dump(mode="json"),
            "agreement": await store.acompute_judge_human_agreement(),
            "actor_id": principal.user_id,
        }

    @app.get("/api/approvals")
    async def list_approvals(
        status: str | None = Query(default=None),
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"approver", "admin"})
        metrics = await store.acompute_approval_metrics()
        approvals = await store.alist_approvals(status=status)
        caller_roles = {r.lower() for r in principal.roles}
        visible_approvals = []
        for a in approvals:
            req_roles = {r.lower() for r in a.required_approver_roles}
            if req_roles and not (caller_roles & req_roles):
                continue
            visible_approvals.append(a.model_dump(mode="json"))
        return {
            "approvals": visible_approvals,
            "metrics": metrics.model_dump(mode="json"),
            "current_actor_id": principal.user_id,
        }

    @app.post("/api/approvals/{approval_id}/decide")
    async def decide_approval(
        approval_id: str,
        req: ApprovalDecisionRequest,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"approver", "admin"})
        existing = await store.aget_approval(approval_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Approval record not found: {approval_id}")
        req_approver_roles = {r.lower() for r in existing.required_approver_roles}
        if not req_approver_roles:
            try:
                plugin = _resolve_plugin(existing.agent_id)
                bundle = _load_bundle(plugin, existing.agent_version or "active")
                tp = bundle.protected_policy.tool_policies.get(existing.tool_name)
                if tp is not None and tp.approver_roles:
                    req_approver_roles = {r.lower() for r in tp.approver_roles}
            except Exception:  # noqa: BLE001
                req_approver_roles = set()
        caller_roles = {r.lower() for r in principal.roles}
        if req_approver_roles and not (caller_roles & req_approver_roles):
            raise HTTPException(
                status_code=403,
                detail=(
                    f"Insufficient approver role for tool '{existing.tool_name}'. "
                    f"Required one of: {sorted(req_approver_roles)}."
                ),
            )
        try:
            decided = await store.adecide_approval(
                approval_id,
                approver_id=principal.user_id,
                decision=req.decision,
                notes=req.notes,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        if decided.status == "approved":
            try:
                exec_result = _execute_approved_record(decided)
                decided = await store.amark_approval_executed(
                    approval_id,
                    actor_id=principal.user_id,
                    result=exec_result,
                )
            except Exception as exc:
                await store.alog_audit_event(
                    "hitl_approval_execution_failed",
                    {
                        "approval_id": approval_id,
                        "actor_id": principal.user_id,
                        "error": str(exc),
                    },
                )
                raise HTTPException(
                    status_code=500, detail=f"Approved action execution failed: {exc}"
                ) from exc

        return {"approval": decided.model_dump(mode="json"), "actor_id": principal.user_id}

    @app.get("/api/jobs")
    async def list_jobs(
        status: JobStatus | None = Query(default=None),  # noqa: B008
        job_type: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=500),
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "admin"})
        jobs = await status_queue.list_jobs(status=status, job_type=job_type, limit=limit)
        return {"jobs": [j.model_dump(mode="json") for j in jobs]}

    @app.get("/api/jobs/dlq")
    async def list_dead_letter_jobs(
        limit: int = Query(default=50, ge=1, le=500),
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "admin"})
        jobs = await status_queue.list_dead_letters(limit=limit)
        return {"dead_letters": [j.model_dump(mode="json") for j in jobs]}

    @app.get("/api/jobs/{job_id}")
    async def get_job_status(
        job_id: str,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "admin"})
        job = await status_queue.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return {"job": job.model_dump(mode="json")}

    @app.post("/api/jobs/{job_id}/retry")
    async def retry_dead_letter_job(
        job_id: str,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"admin"})
        try:
            requeued = await status_queue.requeue_dead_letter(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        await store.alog_audit_event(
            "job_dlq_requeued",
            {
                "job_id": job_id,
                "job_type": requeued.job_type,
                "ref_id": requeued.ref_id,
                "actor_id": principal.user_id,
            },
        )
        return {"job": requeued.model_dump(mode="json"), "actor_id": principal.user_id}

    @app.get("/api/audit-events")
    async def list_audit_events(
        limit: int = Query(default=50, ge=1, le=500),
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"admin"})
        target_store = store.downstream if isinstance(store, OutboxTraceStore) else store
        if hasattr(target_store, "alist_audit_events"):
            return {"events": await target_store.alist_audit_events(limit=limit)}
        audit_log_path = getattr(target_store, "audit_log_path", None)
        if audit_log_path is None or not audit_log_path.exists():
            return {"events": []}
        lines = audit_log_path.read_text(encoding="utf-8").splitlines()
        events = [json.loads(line) for line in lines[-limit:] if line.strip()]
        events.reverse()
        return {"events": events}

    # ------------------------------------------------------------------
    # Phase 5 WS1 (OTLP Trace Ingestion) & WS2 (Fault Attribution)
    # ------------------------------------------------------------------

    def _authenticate_ingest(
        x_api_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> VerifiedPrincipal:
        if x_api_key is not None:
            try:
                return key_mgr.verify_api_key(x_api_key, required_scope="ingest:otlp")
            except AuthError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        if authorization and authorization.strip().lower().startswith("apikey "):
            token = authorization.strip()[7:].strip()
            try:
                return key_mgr.verify_api_key(token, required_scope="ingest:otlp")
            except AuthError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        if authorization:
            try:
                return verifier.verify_bearer_header(authorization)
            except AuthError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        raise HTTPException(status_code=401, detail="Missing tenant API key or bearer token.")

    ingest_principal_dep = Depends(_authenticate_ingest)

    @app.post("/v1/traces")
    async def receive_otlp_traces(
        request: Request,
        profile: str | None = Query(default=None),
        tenant_id: str | None = Query(default=None),
        principal: VerifiedPrincipal = ingest_principal_dep,
    ) -> dict[str, Any]:
        if tenant_id and tenant_id.strip() != principal.tenant_id:
            raise HTTPException(
                status_code=403,
                detail=(
                    f"Tenant mismatch: credentials scoped to '{principal.tenant_id}', "
                    f"not '{tenant_id}'."
                ),
            )
        raw_body = await request.body()
        ctype = request.headers.get("content-type", "application/json")
        try:
            batch = await ingestor.ingest_otlp_payload(
                raw_body,
                tenant_id=principal.tenant_id,
                content_type=ctype,
                preferred_profile=profile,
            )
        except TraceIngestValidationError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error_code": exc.error_code, "message": str(exc)},
            ) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid OTLP trace payload: {exc}") from exc
        return {
            "status": "ok",
            "tenant_id": principal.tenant_id,
            "ingested_count": len(batch.bundles),
            "skipped_duplicates": batch.skipped_duplicates,
            "sampled_metadata_only": batch.sampled_metadata_only,
            "trace_ids": [b.trace_id for b in batch.bundles],
            "fidelity": batch.fidelity.model_dump(mode="json") if batch.fidelity else None,
        }

    @app.post("/api/tenants/{tenant_id}/api-keys")
    async def issue_tenant_api_key(
        tenant_id: str,
        scopes: list[str] | None = None,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"admin"})
        if principal.tenant_id not in {"default", tenant_id}:
            raise HTTPException(status_code=403, detail="Cannot issue API key for another tenant.")
        plaintext, rec = key_mgr.issue_key(
            tenant_id=tenant_id,
            scopes=scopes or ["ingest:otlp"],
            created_by=principal.user_id,
        )
        await store.alog_audit_event(
            "tenant_api_key_issued",
            {
                "tenant_id": tenant_id,
                "key_id": rec.key_id,
                "scopes": rec.scopes,
                "actor_id": principal.user_id,
            },
        )
        return {
            "key_id": rec.key_id,
            "tenant_id": rec.tenant_id,
            "api_key": plaintext,
            "scopes": rec.scopes,
        }

    @app.get("/api/ingest/fidelity")
    async def get_ingest_fidelity(
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "admin"})
        reports = ingestor.get_fidelity_reports(tenant_id=principal.tenant_id)
        return {
            "tenant_id": principal.tenant_id,
            "reports": [r.model_dump(mode="json") for r in reports],
        }

    @app.get("/api/agents/{agent_id}/capability")
    async def get_agent_capability(
        agent_id: str,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"internal", "reviewer", "approver", "admin"})
        try:
            plugin = registry.get(agent_id)
        except KeyError:
            plugin = None
        traces = await store.alist_traces(limit=5)
        has_traces = any(t.agent_id == agent_id for t in traces)
        cap = assess_agent_capability(
            agent_id,
            has_traces=has_traces or (plugin is not None),
            has_verifier_specs=plugin is not None,
            has_bundle_repo=plugin is not None,
            has_environment_adapter=plugin is not None,
            has_datasets=plugin is not None and plugin.datasets_dir.exists(),
            has_routing_integration=False,
        )
        return cap.model_dump(mode="json")

    @app.post("/api/traces/{trace_id}/attribute")
    async def attribute_trace(
        trace_id: str,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "admin"})
        bundle = await store.aget_trace(trace_id)
        if bundle is None:
            raise HTTPException(status_code=404, detail=f"Trace not found: {trace_id}")
        evals = await store.aget_evaluations(trace_id)
        latest_eval = evals[-1] if evals else None
        cal_rep = compute_calibration_analytics(store.list_calibration_items())
        rec = await attr_engine.attribute_failure(
            bundle,
            eval_record=latest_eval,
            unverified_verifier_ids=set(cal_rep.unverified_verifiers),
        )
        return rec.model_dump(mode="json")

    @app.get("/api/traces/{trace_id}/attribution")
    async def get_trace_attribution(
        trace_id: str,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"internal", "reviewer", "approver", "admin"})
        rec = attr_store.get(trace_id, tenant_id=principal.tenant_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Attribution not found for '{trace_id}'.")
        return rec.model_dump(mode="json")

    @app.post("/api/traces/{trace_id}/attribution/override")
    async def override_trace_attribution(
        trace_id: str,
        cause: AttributionCause,
        rationale: str = Query(min_length=3),
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "admin"})
        rec = attr_engine.record_human_override(
            trace_id,
            tenant_id=principal.tenant_id,
            cause=cause,
            actor_id=principal.user_id,
            rationale=rationale,
            trace_store=store,
        )
        return rec.model_dump(mode="json")

    @app.post("/api/deployments/{agent_id}/start")
    async def start_canary_deployment(
        agent_id: str,
        from_version: str = "v1",
        to_version: str = "v2",
        tier: int = 0,
        strategy: DeliveryStrategy = "canary",
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"admin"})
        try:
            dep = canary.start_deployment(
                agent_id=agent_id,
                from_version=from_version,
                to_version=to_version,
                tier=tier,
                actor_id=principal.user_id,
                strategy=strategy,
                tenant_id=principal.tenant_id,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return dep.model_dump(mode="json")

    @app.post("/api/deployments/{agent_id}/kill-switch")
    async def toggle_global_kill_switch(
        agent_id: str,
        enabled: bool = True,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"admin"})
        canary.global_kill_switch = enabled
        await store.alog_audit_event(
            "progressive_kill_switch_toggled",
            {"agent_id": agent_id, "enabled": enabled, "actor_id": principal.user_id},
        )
        return {"agent_id": agent_id, "kill_switch": canary.global_kill_switch}

    @app.get("/api/deployments/{agent_id}/policy")
    async def get_signed_routing_policy(
        agent_id: str,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"internal", "reviewer", "approver", "admin"})
        try:
            pol = canary.get_signed_policy(agent_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"No active deployment policy for '{agent_id}'.") from exc
        return pol.model_dump(mode="json")

    return app


app = create_app()
