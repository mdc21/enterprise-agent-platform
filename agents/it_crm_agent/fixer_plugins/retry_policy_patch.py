"""IT/CRM Domain Fixer Plugin: schema-validated `update_retry_policy` (Functional Spec Sec 4.C)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from agents.it_crm_agent.config import APIRetryPolicy
from eval_framework.fixer_tools import FixerToolRegistry, FixerToolSpec, PatchValidationError
from eval_framework.schemas import AgentBundle


class UpdateRetryPolicyArgs(BaseModel):
    max_retries: int | None = Field(default=None, ge=0, le=5)
    backoff_ms: int | None = Field(default=None, ge=0, le=10_000)
    retryable_status_codes: list[int] | None = None


def _apply_update_retry_policy(bundle: AgentBundle, args: BaseModel) -> tuple[AgentBundle, str]:
    assert isinstance(args, UpdateRetryPolicyArgs)
    updates = {k: v for k, v in args.model_dump(exclude_none=True).items()}
    if not updates:
        raise PatchValidationError("update_retry_policy requires at least one parameter update.")

    current_domain = dict(bundle.domain_config or {})
    current_retry = dict(current_domain.get("retry_policy", {}))
    effective_updates = {k: v for k, v in updates.items() if current_retry.get(k) != v}
    if not effective_updates:
        raise PatchValidationError(
            "No-op patch rejected: all specified retry_policy parameters already match current values."
        )
    validated = APIRetryPolicy.model_validate({**current_retry, **effective_updates})
    current_domain["retry_policy"] = validated.model_dump(mode="json")

    updated_bundle = bundle.model_copy(update={"domain_config": current_domain})
    desc = ", ".join(f"{k}={v!r}" for k, v in effective_updates.items())
    return updated_bundle, f"Updated API retry_policy in domain_config.yaml: {desc}."


def build_update_retry_policy_tool() -> FixerToolSpec:
    return FixerToolSpec(
        name="update_retry_policy",
        tier="domain_plugin",
        description="Tune API retry policy (max_retries, backoff_ms, retryable_status_codes) in domain_config.yaml.",
        args_model=UpdateRetryPolicyArgs,
        handler=_apply_update_retry_policy,
    )


def build_it_crm_fixer_registry() -> FixerToolRegistry:
    registry = FixerToolRegistry(register_core_tools=True)
    registry.register(build_update_retry_policy_tool())
    return registry
