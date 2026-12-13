"""RAG Domain Fixer Plugin: schema-validated `update_retrieval_config` patch tool."""

from __future__ import annotations

from pydantic import BaseModel, Field

from agents.rag_km_agent.config import RerankerMode, RetrievalConfig
from eval_framework.fixer_tools import FixerToolRegistry, FixerToolSpec, PatchValidationError
from eval_framework.schemas import AgentBundle


class UpdateRetrievalConfigArgs(BaseModel):
    """Typed patch arguments for tuning RAG retrieval parameters in domain_config.yaml."""

    top_k: int | None = Field(default=None, ge=1, le=20)
    dense_top_k: int | None = Field(default=None, ge=1, le=50)
    bm25_top_k: int | None = Field(default=None, ge=1, le=50)
    dense_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    bm25_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    recency_boost_weight: float | None = Field(default=None, ge=0.0, le=1.5)
    recency_half_life_days: int | None = Field(default=None, ge=30, le=1825)
    include_deprecated: bool | None = None
    enable_reranker: bool | None = None
    reranker_mode: RerankerMode | None = None
    min_score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)


def _apply_update_retrieval_config(
    bundle: AgentBundle,
    args: BaseModel,
) -> tuple[AgentBundle, str]:
    assert isinstance(args, UpdateRetrievalConfigArgs)
    updates = {k: v for k, v in args.model_dump(exclude_none=True).items()}
    if not updates:
        raise PatchValidationError("update_retrieval_config requires at least one parameter update.")

    current_domain = dict(bundle.domain_config or {})
    current_retrieval = dict(current_domain.get("retrieval", {}))
    effective_updates = {k: v for k, v in updates.items() if current_retrieval.get(k) != v}
    if not effective_updates:
        raise PatchValidationError(
            "No-op patch rejected: all specified retrieval parameters already match current values."
        )
    merged = {**current_retrieval, **effective_updates}

    # Validate merged config against RetrievalConfig schema (enforces bounds & types)
    validated = RetrievalConfig.model_validate(merged)
    if validated.dense_weight == 0.0 and validated.bm25_weight == 0.0:
        raise PatchValidationError("dense_weight and bm25_weight cannot both be 0.0.")

    current_domain["retrieval"] = validated.model_dump(mode="json")
    updated_bundle = bundle.model_copy(update={"domain_config": current_domain})
    changed_desc = ", ".join(f"{k}={v!r}" for k, v in effective_updates.items())
    return updated_bundle, f"Updated retrieval config in domain_config.yaml: {changed_desc}."


def build_update_retrieval_config_tool() -> FixerToolSpec:
    return FixerToolSpec(
        name="update_retrieval_config",
        tier="domain_plugin",
        description=(
            "Tune RAG retrieval parameters in domain_config.yaml (top_k, dense_weight, "
            "bm25_weight, recency_boost_weight, include_deprecated, enable_reranker, "
            "reranker_mode, min_score_threshold)."
        ),
        args_model=UpdateRetrievalConfigArgs,
        handler=_apply_update_retrieval_config,
    )


def build_rag_fixer_registry() -> FixerToolRegistry:
    """Create a FixerToolRegistry with Core Platform Tools + RAG Domain Plugin Tools."""
    registry = FixerToolRegistry(register_core_tools=True)
    registry.register(build_update_retrieval_config_tool())
    return registry
