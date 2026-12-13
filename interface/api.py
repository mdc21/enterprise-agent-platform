"""FastAPI Gateway & Trace/Eval Viewer API — Phase 3.5 Wave 1 Hardened.

Security & Trust Guarantees:
- Verified JWT/OIDC bearer authentication on all API endpoints (roles & user_id come
  strictly from verified token claims; never from JSON request bodies or bare headers).
- No client-side `gated: false` bypass (ungated mode only via server env `EVAL_ALLOW_UNGATED_DEV=true`
  and `admin` role).
- No client-side `target_jsonl` arbitrary filesystem writes (server derives allowlisted dataset path).
- Strict `^v\\d+$` version validation (prevents version path traversal).
- Role enforcement (`reviewer`/`admin` on calibration, regression, audit; `approver`/`admin`
  on HITL approvals) + actor attribution on every mutation.
- First-class HITL approval queue (`/api/approvals`) with four-eyes separation & exactly-once execution.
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
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agents.it_crm_agent.agent import ITCRMAgent
from agents.it_crm_agent.config import (
    DEFAULT_DATASETS_DIR as IT_CRM_DATASETS_DIR,
)
from agents.it_crm_agent.config import (
    IT_CRM_ROOT,
    load_it_crm_bundle,
    parse_it_crm_domain_config,
)
from agents.it_crm_agent.mock_api_adapter import ITCRMMockAPIAdapter
from agents.it_crm_agent.verifiers import build_it_crm_verifier_registry
from agents.rag_km_agent.config import (
    AGENT_ROOT as RAG_AGENT_ROOT,
)
from agents.rag_km_agent.config import (
    DEFAULT_DATASETS_DIR as RAG_DATASETS_DIR,
)
from agents.rag_km_agent.config import (
    DEFAULT_PERSIST_DIR,
    load_agent_bundle,
    parse_rag_domain_config,
)
from agents.rag_km_agent.embeddings import build_embedding_provider
from agents.rag_km_agent.generator import RAGGeneratorAgent
from agents.rag_km_agent.local_rag import LocalRAGEnvironment
from agents.rag_km_agent.models import RetrievalFilter
from agents.rag_km_agent.verifiers import build_rag_verifier_registry
from eval_framework.auth import (
    AuthError,
    TokenVerifier,
    VerifiedPrincipal,
    require_any_role,
    validate_version_id,
)
from eval_framework.llm_gateway import LLMGateway
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.schemas import AgentBundle, HITLApprovalRecord
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import VerifierEngine
from eval_framework.version_registry import VersionRegistry

STATIC_DIR = Path(__file__).resolve().parent / "static"

ALLOWED_AGENT_DIRS: dict[str, Path] = {
    "rag_km_agent": RAG_AGENT_ROOT,
    "it_crm_agent": IT_CRM_ROOT,
}
ALLOWED_DATASET_DIRS: dict[str, Path] = {
    "rag_km_agent": RAG_DATASETS_DIR,
    "it_crm_agent": IT_CRM_DATASETS_DIR,
}
ALLOWED_PROMOTE_SPLITS: frozenset[str] = frozenset({"failures", "train", "val"})

ApprovalExecutor = Callable[[HITLApprovalRecord], Any]


def _validate_version_or_active(value: str) -> str:
    cleaned = value.strip()
    if cleaned.lower() == "active":
        return "active"
    return validate_version_id(cleaned)


class RAGChatRequest(BaseModel):
    """Strict request schema: rejects unknown fields like `roles`, `user_id`, or `gated`."""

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
    """Strict request schema: rejects unknown fields like `roles` or `user_id`."""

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
    """Server derives dataset path strictly from validated agent_id + split (no target_jsonl)."""

    model_config = ConfigDict(extra="forbid")

    agent_id: Literal["rag_km_agent", "it_crm_agent"] = "rag_km_agent"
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


def _default_it_crm_approval_executor(
    shared_adapter: ITCRMMockAPIAdapter,
) -> ApprovalExecutor:
    """Execute an approved IT/CRM tool once with its deterministic idempotency_key."""

    def _execute(record: HITLApprovalRecord) -> Any:
        if not shared_adapter._initialized:
            shared_adapter.setup({})
        tools = shared_adapter.get_tools()
        tool_fn = tools.get(record.tool_name)
        if tool_fn is None:
            raise ValueError(f"No approval executor available for tool '{record.tool_name}'.")
        return tool_fn(**record.arguments, idempotency_key=record.idempotency_key)

    return _execute


def create_app(
    *,
    trace_store: SQLiteTraceStore | None = None,
    llm_gateway: LLMGateway | None = None,
    rag_env: LocalRAGEnvironment | None = None,
    rag_bundle_override: Any | None = None,
    it_crm_bundle_override: Any | None = None,
    token_verifier: TokenVerifier | None = None,
    dataset_dirs_override: dict[str, Path] | None = None,
    agent_dirs_override: dict[str, Path] | None = None,
    approval_executor: ApprovalExecutor | None = None,
    max_async_concurrency: int = 8,
) -> FastAPI:
    """Create a hardened FastAPI app with verified JWT/OIDC auth, HITL approvals & graceful drain."""
    load_dotenv()

    stage2_tasks: set[asyncio.Task[Any]] = set()

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        yield
        if stage2_tasks:
            await asyncio.gather(*list(stage2_tasks), return_exceptions=True)

    app = FastAPI(
        title="Enterprise Self-Healing Agentic Platform Gateway",
        version="0.3.5",
        description="Verified-Auth Online Quality Gates, HITL Approvals, and Auditable Trace Viewer.",
        lifespan=_lifespan,
    )
    app.state.stage2_tasks = stage2_tasks

    store = trace_store or SQLiteTraceStore(os.getenv("EVAL_STORE_DIR", ".eval_store"))
    gateway = llm_gateway or LLMGateway()
    verifier = token_verifier or TokenVerifier()
    dataset_dirs = dataset_dirs_override or ALLOWED_DATASET_DIRS
    agent_dirs = agent_dirs_override or ALLOWED_AGENT_DIRS
    env_holder: dict[str, LocalRAGEnvironment | None] = {"rag_env": rag_env}

    shared_crm_adapter = ITCRMMockAPIAdapter()
    shared_crm_adapter.setup({})
    exec_approved_tool = approval_executor or _default_it_crm_approval_executor(shared_crm_adapter)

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

    def _get_rag_bundle(version: str):
        validated = _validate_version_or_active(version)
        if rag_bundle_override is not None:
            return rag_bundle_override
        versions_dir = agent_dirs["rag_km_agent"] / "versions"
        return load_agent_bundle(version=validated, versions_dir=versions_dir)

    def _get_it_crm_bundle(version: str):
        validated = _validate_version_or_active(version)
        if it_crm_bundle_override is not None:
            return it_crm_bundle_override
        versions_dir = agent_dirs["it_crm_agent"] / "versions"
        return load_it_crm_bundle(version=validated, versions_dir=versions_dir)

    def _get_rag_env(version: str) -> LocalRAGEnvironment:
        if env_holder["rag_env"] is not None:
            return env_holder["rag_env"]
        bundle = _get_rag_bundle(version)
        domain_cfg = parse_rag_domain_config(bundle)
        provider = build_embedding_provider(
            backend=os.getenv("RAG_EMBEDDING_BACKEND"),
            model=domain_cfg.embedding.model,
            output_dimensionality=domain_cfg.embedding.dimensions,
        )
        persist_dir = Path(os.getenv("RAG_PERSIST_DIR") or DEFAULT_PERSIST_DIR)
        env = LocalRAGEnvironment(embedding_provider=provider, persist_dir=persist_dir)
        env_holder["rag_env"] = env
        return env

    @app.get("/", include_in_schema=False)
    async def serve_ui():
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Trace Viewer UI not found.")
        return FileResponse(index_path)

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "store_dir": str(store.store_dir),
            "traces_count": len(store.list_traces(limit=1000)),
            "pending_regressions": len(store.list_regression_candidates(include_promoted=False)),
            "pending_calibrations": len(store.list_calibration_items(status="pending")),
            "pending_approvals": len(store.list_approvals(status="pending")),
        }

    @app.get("/api/agents")
    async def list_agents(
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        agents_info = []
        for loader in (_get_rag_bundle, _get_it_crm_bundle):
            bundle = loader("active")
            agents_info.append(
                {
                    "agent_id": bundle.manifest.agent_id,
                    "version": bundle.manifest.version,
                    "evaluator_digest": bundle.protected_digest,
                    "description": bundle.manifest.description,
                    "execution_profile": bundle.manifest.execution_profile.model_dump(mode="json"),
                    "model_routing": bundle.manifest.model_routing.model_dump(mode="json"),
                    "verifiers": [v.model_dump(mode="json") for v in bundle.verifiers],
                }
            )
        return {"agents": agents_info, "actor": principal.user_id}

    @app.get("/api/agents/{agent_id}/versions")
    async def get_agent_versions(
        agent_id: Literal["rag_km_agent", "it_crm_agent"],
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "approver", "admin"})
        registry = VersionRegistry(agent_dirs[agent_id])
        active_cfg = registry.read_active_config()
        return {
            "agent_id": agent_id,
            "active_version": active_cfg.active_version,
            "versions": registry.list_versions(),
            "active_config": active_cfg.model_dump(mode="json"),
        }

    @app.post("/api/agents/{agent_id}/rollback")
    async def rollback_agent_version(
        agent_id: Literal["rag_km_agent", "it_crm_agent"],
        req: RollbackVersionRequest,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"admin"})
        registry = VersionRegistry(agent_dirs[agent_id])
        try:
            previous = registry.resolve_active_version()
            target = registry.rollback(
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
            "reason": req.reason,
        }

    @app.post("/api/agents/{agent_id}/promote-override")
    async def promote_candidate_override(
        agent_id: Literal["rag_km_agent", "it_crm_agent"],
        req: HumanOverridePromoteRequest,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"approver", "admin"})
        registry = VersionRegistry(agent_dirs[agent_id])
        cand_dir = (registry.candidates_dir / req.candidate_run_id).resolve()
        if cand_dir.parent != registry.candidates_dir.resolve() or not cand_dir.exists():
            raise HTTPException(
                status_code=404, detail=f"Candidate '{req.candidate_run_id}' not found."
            )
        # Tampering is NEVER overridable — enforce protected digest equality against active baseline
        baseline_bundle = registry.load_version("active")
        candidate_bundle = AgentBundle.from_dir(cand_dir)
        if candidate_bundle.protected_digest != baseline_bundle.protected_digest:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Tampering detected: candidate protected policy/evaluator digest differs "
                    "from active baseline. Human override is forbidden."
                ),
            )
        new_version = registry.promote_candidate(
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

    @app.post("/api/chat/rag")
    async def chat_rag(
        req: RAGChatRequest,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        try:
            bundle = _get_rag_bundle(req.version)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        env = _get_rag_env(req.version)
        u_ctx = principal.to_user_context()
        filters = RetrievalFilter(
            departments=[req.department] if req.department else None,
            include_deprecated=True if req.include_deprecated else None,
        )
        agent = RAGGeneratorAgent(rag_env=env, bundle=bundle, llm_gateway=gateway)

        # Ungated mode is NEVER client-controllable; allowed only via dev env var + admin role
        allow_ungated_dev = (
            os.getenv("EVAL_ALLOW_UNGATED_DEV", "").lower() == "true"
            and "admin" in {r.lower() for r in principal.roles}
        )
        if allow_ungated_dev:
            exec_bundle = await agent.execute_bundle(
                req.query,
                user_context=u_ctx,
                filters=filters,
                environment="production",
            )
            exec_bundle.assurance_level = "degraded"
            exec_bundle.degraded_reasons.append("ungated_dev_env_override")
            store.save_trace(exec_bundle)
            return {
                "trace_id": exec_bundle.trace_id,
                "agent_version": exec_bundle.agent_version,
                "answer": exec_bundle.output,
                "fallback_triggered": False,
                "retries_used": 0,
                "assurance_level": exec_bundle.assurance_level,
                "citations": exec_bundle.domain_artifacts.get("citations", []),
                "latency_ms": exec_bundle.latency_ms,
                "evaluation": None,
            }

        registry = build_rag_verifier_registry(gateway, bundle)
        engine = VerifierEngine(registry, trace_store=store)
        gate = OnlineGateMiddleware(
            engine,
            store,
            max_async_concurrency=max_async_concurrency,
            background_tasks=stage2_tasks,
        )

        async def _run_turn(q: str, feedback: str | None, attempt: int):
            return await agent.execute_bundle(
                q,
                user_context=u_ctx,
                filters=filters,
                revision_feedback=feedback,
                environment="production",
            )

        outcome = await gate.execute_with_gates(
            task_input=req.query,
            agent_bundle=bundle,
            run_agent=_run_turn,
            schedule_async_grading=True,
        )
        if req.await_async_grading:
            await gate.drain_background_tasks()

        evals = store.get_evaluations(outcome.bundle.trace_id)
        latest_eval = evals[-1] if evals else outcome.pre_delivery_eval
        return {
            "trace_id": outcome.bundle.trace_id,
            "agent_version": outcome.bundle.agent_version,
            "answer": outcome.delivered_output,
            "fallback_triggered": outcome.fallback_triggered,
            "retries_used": outcome.retries_used,
            "assurance_level": outcome.bundle.assurance_level,
            "degraded_reasons": outcome.bundle.degraded_reasons,
            "citations": outcome.bundle.domain_artifacts.get("citations", []),
            "latency_ms": outcome.bundle.latency_ms,
            "evaluation": latest_eval.model_dump(mode="json"),
        }

    @app.post("/api/agents/it-crm/run")
    async def run_it_crm(
        req: ITCRMRunRequest,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        try:
            bundle = _get_it_crm_bundle(req.version)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        domain_cfg = parse_it_crm_domain_config(bundle)
        u_ctx = principal.to_user_context()
        registry = build_it_crm_verifier_registry(gateway, bundle)
        engine = VerifierEngine(registry, trace_store=store)
        gate = OnlineGateMiddleware(
            engine,
            store,
            max_async_concurrency=max_async_concurrency,
            background_tasks=stage2_tasks,
        )
        agent = ITCRMAgent(bundle=bundle, llm_gateway=gateway, online_gate=gate)

        async def _run_turn(q: str, feedback: str | None, attempt: int):
            adapter = ITCRMMockAPIAdapter(retry_policy=domain_cfg.retry_policy)
            adapter.setup(req.seed_config)
            try:
                exec_bundle = await agent.execute_bundle(
                    q,
                    tools=adapter.get_tools(),
                    user_context=u_ctx,
                    environment="production",
                    revision_feedback=feedback,
                )
            finally:
                final_state = adapter.capture_state()
            exec_bundle.final_env_state = final_state
            return exec_bundle

        outcome = await gate.execute_with_gates(
            task_input=req.query,
            agent_bundle=bundle,
            run_agent=_run_turn,
            schedule_async_grading=True,
        )
        if req.await_async_grading:
            await gate.drain_background_tasks()

        evals = store.get_evaluations(outcome.bundle.trace_id)
        latest_eval = evals[-1] if evals else outcome.pre_delivery_eval
        return {
            "trace_id": outcome.bundle.trace_id,
            "agent_version": outcome.bundle.agent_version,
            "output": outcome.delivered_output,
            "hitl_escalated": outcome.bundle.hitl_escalated,
            "fallback_triggered": outcome.fallback_triggered,
            "retries_used": outcome.retries_used,
            "assurance_level": outcome.bundle.assurance_level,
            "tool_calls": [tc.model_dump(mode="json") for tc in outcome.bundle.tool_calls],
            "final_env_state": outcome.bundle.final_env_state,
            "evaluation": latest_eval.model_dump(mode="json"),
        }

    @app.get("/api/traces")
    async def list_traces(
        agent_version: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=500),
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "approver", "admin"})
        traces = store.list_traces(agent_version=agent_version, limit=limit)
        items = []
        for t in traces:
            evals = store.get_evaluations(t.trace_id)
            latest = evals[-1] if evals else None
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
                }
            )
        return {"traces": items}

    @app.get("/api/traces/{trace_id}")
    async def get_trace_detail(
        trace_id: str,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "approver", "admin"})
        trace = store.get_trace(trace_id)
        if trace is None:
            raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found.")
        evals = store.get_evaluations(trace_id)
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
        cands = store.list_regression_candidates(include_promoted=include_promoted)
        return {"candidates": [c.model_dump(mode="json") for c in cands]}

    @app.post("/api/regressions/{candidate_id}/review")
    async def review_regression(
        candidate_id: str,
        req: RegressionReviewRequest,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "admin"})
        try:
            reviewed = store.review_regression_candidate(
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
        _require_roles(principal, {"reviewer", "admin"})
        body = req or PromoteRegressionRequest()
        base_dir = dataset_dirs.get(body.agent_id)
        if base_dir is None or body.split not in ALLOWED_PROMOTE_SPLITS:
            raise HTTPException(status_code=400, detail="Unsupported agent_id or dataset split.")
        target = (base_dir.resolve() / f"{body.split}.jsonl").resolve()
        if target.parent != base_dir.resolve():
            raise HTTPException(status_code=400, detail="Invalid dataset destination.")
        try:
            promoted = store.promote_regression_candidate_to_jsonl(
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

    @app.get("/api/calibration")
    async def list_calibration(
        status: str | None = Query(default=None),
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "admin"})
        items = store.list_calibration_items(status=status)
        agreement = store.compute_judge_human_agreement()
        return {
            "items": [i.model_dump(mode="json") for i in items],
            "agreement": agreement,
        }

    @app.post("/api/calibration/{audit_id}/review")
    async def review_calibration(
        audit_id: str,
        req: HumanCalibrationReviewRequest,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "admin"})
        try:
            updated = store.record_human_calibration(
                audit_id,
                human_scores=req.human_scores,
                reviewer_notes=req.reviewer_notes,
                actor_id=principal.user_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "item": updated.model_dump(mode="json"),
            "agreement": store.compute_judge_human_agreement(),
            "actor_id": principal.user_id,
        }

    @app.get("/api/approvals")
    async def list_approvals(
        status: str | None = Query(default=None),
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"approver", "admin"})
        approvals = store.list_approvals(status=status)
        return {"approvals": [a.model_dump(mode="json") for a in approvals]}

    @app.post("/api/approvals/{approval_id}/decide")
    async def decide_approval(
        approval_id: str,
        req: ApprovalDecisionRequest,
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"approver", "admin"})
        try:
            decided = store.decide_approval(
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
                exec_result = exec_approved_tool(decided)
                decided = store.mark_approval_executed(
                    approval_id,
                    actor_id=principal.user_id,
                    result=exec_result,
                )
            except Exception as exc:
                store.log_audit_event(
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

    @app.get("/api/audit-events")
    async def list_audit_events(
        limit: int = Query(default=50, ge=1, le=500),
        principal: VerifiedPrincipal = principal_dep,
    ) -> dict[str, Any]:
        _require_roles(principal, {"reviewer", "admin"})
        if not store.audit_log_path.exists():
            return {"events": []}
        lines = store.audit_log_path.read_text(encoding="utf-8").splitlines()
        events = [json.loads(line) for line in lines[-limit:] if line.strip()]
        events.reverse()
        return {"events": events}

    return app


app = create_app()
