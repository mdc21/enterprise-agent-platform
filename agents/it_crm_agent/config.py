"""Typed domain configuration and AgentBundle loader for it_crm_agent."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from eval_framework.auth import validate_version_id
from eval_framework.schemas import AgentBundle
from eval_framework.version_registry import VersionRegistry

IT_CRM_ROOT = Path(__file__).resolve().parent
DEFAULT_VERSIONS_DIR = IT_CRM_ROOT / "versions"
DEFAULT_CANDIDATES_DIR = IT_CRM_ROOT / "candidates"
DEFAULT_DATASETS_DIR = IT_CRM_ROOT / "datasets"


class APIRetryPolicy(BaseModel):
    """Retry policy for simulated/external IT & CRM REST endpoints."""

    max_retries: int = Field(default=1, ge=0, le=5)
    backoff_ms: int = Field(default=50, ge=0, le=10_000)
    retryable_status_codes: list[int] = Field(default_factory=lambda: [429, 502, 503, 504])


class ITCRMDomainConfig(BaseModel):
    """Strongly typed view of AgentBundle.domain_config for it_crm_agent."""

    retry_policy: APIRetryPolicy = Field(default_factory=APIRetryPolicy)
    refund_auto_limit_usd: float = Field(default=500.0, ge=0.0, le=10_000.0)
    allowed_ticket_statuses: list[str] = Field(
        default_factory=lambda: ["open", "in_progress", "pending_customer", "resolved", "escalated"]
    )


def parse_it_crm_domain_config(bundle: AgentBundle) -> ITCRMDomainConfig:
    return ITCRMDomainConfig.model_validate(bundle.domain_config or {})


def load_it_crm_bundle(
    version: str = "active",
    versions_dir: Path | None = None,
) -> AgentBundle:
    """Load an immutable canonical AgentBundle (resolves `active.yaml` when version='active')."""
    base_dir = (versions_dir or DEFAULT_VERSIONS_DIR).resolve()
    if version.strip().lower() == "active":
        registry = VersionRegistry(base_dir.parent)
        validated_version = registry.resolve_active_version()
    else:
        validated_version = validate_version_id(version)
    bundle_dir = (base_dir / validated_version).resolve()
    if bundle_dir.parent != base_dir:
        raise ValueError(f"Version path traversal blocked: '{version}'")
    return AgentBundle.from_dir(bundle_dir)
