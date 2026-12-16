"""Core domain-agnostic schemas for the Enterprise Self-Healing Agentic Platform.

Zero RAG-specific logic lives here; domain agents attach domain-specific data
through `AgentBundle.domain_config` and `ExecutionBundle.domain_artifacts`.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

CURRENT_SCHEMA_VERSION = "1.0"
SUPPORTED_SCHEMA_VERSIONS: frozenset[str] = frozenset({"1.0", "2.0"})


def validate_schema_version(value: str) -> str:
    cleaned = str(value).strip()
    if cleaned not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported schema_version '{cleaned}'. Supported: {sorted(SUPPORTED_SCHEMA_VERSIONS)}. "
            "See docs/SCHEMA_MIGRATIONS.md for upgrade guidance."
        )
    return cleaned


def migrate_manifest_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Upgrade legacy pre-Phase-4 manifests (without schema_version) to 1.0."""
    data = dict(raw)
    if "schema_version" not in data or not data["schema_version"]:
        data["schema_version"] = CURRENT_SCHEMA_VERSION
    return data


def migrate_execution_bundle_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Upgrade legacy pre-Phase-4 ExecutionBundles (without schema_version) to 1.0."""
    data = dict(raw)
    if "schema_version" not in data or not data["schema_version"]:
        data["schema_version"] = CURRENT_SCHEMA_VERSION
    return data

ExecutionProfileMode = Literal["interactive", "async_batch"]
VerifierMode = Literal["pre_action", "pre_delivery", "async_post"]
VerifierKind = Literal["deterministic", "fast_llm", "cross_model_llm"]
EnvironmentMode = Literal["production", "offline_eval"]
FailMode = Literal["fail_closed", "degrade", "fail_open"]
AssuranceLevel = Literal["full", "degraded", "failed_closed"]
ApprovalStatus = Literal["pending", "approved", "rejected", "expired"]
PromotionVerdict = Literal["promote", "reject", "inconclusive"]
ValidityStatus = Literal[
    "valid",
    "invalid_error_rate",
    "tampering_detected",
    "judge_unverified",
]
PowerStatus = Literal["adequate", "insufficient_power"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Versioned Agent Bundle (/versions/vN/) — Tech Spec Section 3.A
# ---------------------------------------------------------------------------


class ExecutionProfileConfig(BaseModel):
    """Configurable latency, retry, and SLA profile per Agent Bundle."""

    mode: ExecutionProfileMode = "interactive"
    blocking_timeout_ms: int = Field(default=800, ge=50, le=300_000)
    max_revision_retries: int = Field(default=1, ge=0, le=5)
    max_latency_increase_pct: float = Field(default=0.15, ge=0.0, le=2.0)
    max_cost_increase_pct: float = Field(default=0.15, ge=0.0, le=2.0)
    enable_mid_run_abort: bool = False


class ModelRoutingConfig(BaseModel):
    """Provider-routed model configuration enforcing cross-model judge isolation."""

    generator_model: str
    fast_judge_model: str
    cross_model_judge_model: str
    fixer_model: str
    attribution_model: str | None = None
    simulator_model: str | None = None
    strict_simulator_provider_isolation: bool = False
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1024, ge=64, le=16384)
    enforce_cross_model_isolation: bool = True


class VerifierSpec(BaseModel):
    """Declarative verifier specification stored in verifiers.yaml."""

    verifier_id: str
    mode: VerifierMode
    kind: VerifierKind
    scope: Literal["turn", "session"] = "turn"
    weight: float = Field(ge=0.0, le=10.0)
    threshold: float = Field(ge=0.0, le=1.0)
    enabled: bool = True
    on_error: FailMode = "fail_closed"
    on_timeout: FailMode = "fail_closed"
    paired_with: str | None = None
    activation_expression: str | None = None
    requires_artifacts: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _reject_fail_open_pre_action(self) -> VerifierSpec:
        if self.mode == "pre_action" and (
            self.on_error == "fail_open" or self.on_timeout == "fail_open"
        ):
            raise ValueError(
                f"Verifier '{self.verifier_id}': mode='pre_action' is unconditionally fail-closed "
                "and cannot set on_error='fail_open' or on_timeout='fail_open' (T35-2-4)."
            )
        return self


class FewShotExample(BaseModel):
    """Structured few-shot trajectory stored in prompts/few_shots.json."""

    id: str = Field(default_factory=lambda: f"fs_{uuid4().hex[:8]}")
    input: str
    ideal_trajectory: dict[str, Any] | str
    notes: str = ""


class AgentManifest(BaseModel):
    """Top-level manifest.yaml for an immutable Agent Bundle."""

    schema_version: str = Field(default=CURRENT_SCHEMA_VERSION)
    agent_id: str
    version: str
    description: str = ""
    execution_profile: ExecutionProfileConfig = Field(default_factory=ExecutionProfileConfig)
    model_routing: ModelRoutingConfig
    prompt_max_tokens: int = Field(default=2000, ge=100, le=32000)
    regression_reward_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    promotion_min_reward_gain: float = Field(default=0.03, ge=0.0, le=1.0)
    calibration_sample_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    fallback_message: str | None = Field(
        default=None,
        description="Domain-specific safe fallback message delivered when Hook 2 fails closed.",
    )
    tool_schemas: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @field_validator("schema_version")
    @classmethod
    def _validate_sv(cls, v: str) -> str:
        return validate_schema_version(v)


class ToolPolicyConfig(BaseModel):
    """Protected per-tool security & policy limits (never editable by Fixer)."""

    mutating: bool = False
    risk_level: Literal["low", "medium", "high"] = "low"
    required_roles: list[str] = Field(default_factory=list)
    approver_roles: list[str] = Field(default_factory=list)
    required_params: list[str] = Field(default_factory=list)
    policy_limits: dict[str, Any] = Field(default_factory=dict)


class GatePolicyConfig(BaseModel):
    """Protected Promotion Gate & Statistical Gate v2 parameters (never editable by Fixer)."""

    min_reward_gain: float = Field(default=0.03, ge=0.0, le=1.0)
    aa_noise_multiplier_k: float = Field(default=2.0, ge=0.0, le=10.0)
    max_verifier_regression_tol: float = Field(default=0.02, ge=0.0, le=1.0)
    max_latency_increase_pct: float = Field(default=0.15, ge=0.0, le=2.0)
    max_cost_increase_pct: float = Field(default=0.15, ge=0.0, le=2.0)
    min_tasks: int = Field(default=15, ge=1, le=1000)
    max_invalid_trial_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    max_activation_shift: float = Field(default=0.15, ge=0.0, le=1.0)
    bootstrap_resamples: int = Field(default=2000, ge=100, le=50_000)
    bootstrap_confidence: float = Field(default=0.90, ge=0.50, le=0.99)
    regression_reward_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    calibration_sample_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    # Wave D2: Calibration-gated promotion tolerances
    max_judge_mae_tolerance: float = Field(default=0.20, ge=0.0, le=1.0)
    min_calibration_labels: int = Field(default=10, ge=1, le=1000)
    protected_prompt_sections: list[str] = Field(
        default_factory=list,
        description="Prompt ## section headings that Fixer edit_prompt_section is forbidden to modify.",
    )


class ProtectedPolicyBundle(BaseModel):
    """Protected policy & evaluator configuration separated from tunable artifacts.

    Hashed deterministically into `evaluator_digest`. The Fixer cannot modify these files;
    if a candidate's digest differs from the baseline's, Promotion Gate rejects as tampering.
    """

    verifiers: list[VerifierSpec] = Field(default_factory=list)
    tool_policies: dict[str, ToolPolicyConfig] = Field(default_factory=dict)
    gate_policy: GatePolicyConfig = Field(default_factory=GatePolicyConfig)

    def compute_digest(self) -> str:
        canonical = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AgentBundle(BaseModel):
    """Immutable, Git-tracked Agent Bundle split into tunable files & protected policy/ files."""

    manifest: AgentManifest
    prompts: dict[str, str] = Field(default_factory=dict)
    few_shots: list[FewShotExample] = Field(default_factory=list)
    domain_config: dict[str, Any] = Field(default_factory=dict)
    verifiers: list[VerifierSpec] = Field(default_factory=list)
    protected_policy: ProtectedPolicyBundle = Field(default_factory=ProtectedPolicyBundle)
    bundle_dir: Path | None = None

    @property
    def protected_digest(self) -> str:
        """SHA-256 digest of protected policy & evaluator files."""
        return self.protected_policy.compute_digest()

    @property
    def bundle_digest(self) -> str:
        """SHA-256 digest over the complete AgentBundle (tunable + protected artifacts)."""
        canonical = json.dumps(
            {
                "manifest": self.manifest.model_dump(mode="json"),
                "prompts": dict(sorted(self.prompts.items())),
                "few_shots": [fs.model_dump(mode="json") for fs in self.few_shots],
                "domain_config": self.domain_config,
                "protected_digest": self.protected_digest,
            },
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(canonical.encode()).hexdigest()

    @classmethod
    def from_dir(cls, bundle_dir: Path | str) -> AgentBundle:
        root = Path(bundle_dir)
        manifest_path = root / "manifest.yaml"
        if not manifest_path.exists():
            raise FileNotFoundError(f"AgentBundle manifest.yaml not found at {manifest_path}")

        allowed_top = {
            "manifest.yaml",
            "domain_config.yaml",
            "prompts",
            "policy",
            "verifiers.yaml",
            "bundle_digests.json",
            "audit_report.md",
            "fixer_report.json",
        }
        for child in sorted(root.iterdir()):
            if child.name.startswith("."):
                continue
            if child.name.startswith("checkpoint_") and child.suffix in {".jsonl", ".json"}:
                continue
            if child.name not in allowed_top:
                raise ValueError(
                    f"Unclassified bundle artifact '{child.name}' in '{root}': "
                    "every file must belong to tunable or protected policy schema (T35-7-4)."
                )

        manifest = AgentManifest.model_validate(
            migrate_manifest_dict(
                yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
            )
        )

        prompts_dir = root / "prompts"
        prompts: dict[str, str] = {}
        few_shots: list[FewShotExample] = []
        if prompts_dir.exists():
            for child in sorted(prompts_dir.iterdir()):
                if child.name.startswith("."):
                    continue
                if child.is_dir() or not (
                    child.name.endswith(".md") or child.name == "few_shots.json"
                ):
                    raise ValueError(
                        f"Unclassified file '{child.name}' inside prompts/ of '{root}' (T35-7-4)."
                    )
            for md_file in sorted(prompts_dir.glob("*.md")):
                prompts[md_file.name] = md_file.read_text(encoding="utf-8").strip()
            fs_path = prompts_dir / "few_shots.json"
            if fs_path.exists():
                raw_fs = json.loads(fs_path.read_text(encoding="utf-8"))
                few_shots = [FewShotExample.model_validate(item) for item in raw_fs]

        domain_cfg_path = root / "domain_config.yaml"
        domain_config = (
            yaml.safe_load(domain_cfg_path.read_text(encoding="utf-8")) or {}
            if domain_cfg_path.exists()
            else {}
        )

        # Protected files under policy/ (with backward-compatible fallback to legacy top-level files)
        policy_dir = root / "policy"
        if policy_dir.exists():
            allowed_policy = {"verifiers.yaml", "tool_policy.yaml", "gate_policy.yaml"}
            for child in sorted(policy_dir.iterdir()):
                if child.name.startswith("."):
                    continue
                if child.is_dir() or child.name not in allowed_policy:
                    raise ValueError(
                        f"Unclassified file '{child.name}' inside policy/ of '{root}' (T35-7-4)."
                    )
        verifiers_path = (
            policy_dir / "verifiers.yaml"
            if (policy_dir / "verifiers.yaml").exists()
            else root / "verifiers.yaml"
        )
        verifiers: list[VerifierSpec] = []
        if verifiers_path.exists():
            raw_v = yaml.safe_load(verifiers_path.read_text(encoding="utf-8")) or {}
            v_list = raw_v.get("verifiers", raw_v) if isinstance(raw_v, dict) else raw_v
            verifiers = [VerifierSpec.model_validate(item) for item in v_list]

        tool_policy_path = policy_dir / "tool_policy.yaml"
        tool_policies: dict[str, ToolPolicyConfig] = {}
        if tool_policy_path.exists():
            raw_tp = yaml.safe_load(tool_policy_path.read_text(encoding="utf-8")) or {}
            tp_map = raw_tp.get("tools", raw_tp) if isinstance(raw_tp, dict) else {}
            tool_policies = {
                name: ToolPolicyConfig.model_validate(cfg) for name, cfg in tp_map.items()
            }
        else:
            # Backward-compatible extraction from manifest.tool_schemas
            for name, schema in manifest.tool_schemas.items():
                tool_policies[name] = ToolPolicyConfig(
                    mutating=bool(schema.get("mutating", False)),
                    risk_level=schema.get("risk_level", "low"),
                    required_roles=list(schema.get("required_roles", [])),
                    approver_roles=list(schema.get("approver_roles", [])),
                    required_params=list(schema.get("required_params", [])),
                    policy_limits=dict(schema.get("policy_limits", {})),
                )

        gate_policy_path = policy_dir / "gate_policy.yaml"
        if gate_policy_path.exists():
            raw_gp = yaml.safe_load(gate_policy_path.read_text(encoding="utf-8")) or {}
            gate_policy = GatePolicyConfig.model_validate(raw_gp)
        else:
            gate_policy = GatePolicyConfig(
                min_reward_gain=manifest.promotion_min_reward_gain,
                max_latency_increase_pct=manifest.execution_profile.max_latency_increase_pct,
                max_cost_increase_pct=manifest.execution_profile.max_cost_increase_pct,
                regression_reward_threshold=manifest.regression_reward_threshold,
                calibration_sample_rate=manifest.calibration_sample_rate,
            )

        protected = ProtectedPolicyBundle(
            verifiers=verifiers,
            tool_policies=tool_policies,
            gate_policy=gate_policy,
        )

        return cls(
            manifest=manifest,
            prompts=prompts,
            few_shots=few_shots,
            domain_config=domain_config,
            verifiers=verifiers,
            protected_policy=protected,
            bundle_dir=root,
        )

    def save_to_dir(self, target_dir: Path | str) -> Path:
        root = Path(target_dir)
        prompts_dir = root / "prompts"
        policy_dir = root / "policy"
        if policy_dir.exists():
            allowed_policy = {"verifiers.yaml", "tool_policy.yaml", "gate_policy.yaml"}
            for child in sorted(policy_dir.iterdir()):
                if child.name.startswith("."):
                    continue
                if child.is_dir() or child.name not in allowed_policy:
                    raise ValueError(
                        f"Unclassified file '{child.name}' inside policy/ of '{root}' (T35-7-4)."
                    )
        prompts_dir.mkdir(parents=True, exist_ok=True)
        policy_dir.mkdir(parents=True, exist_ok=True)

        # Tunable files
        (root / "manifest.yaml").write_text(
            yaml.safe_dump(self.manifest.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
        )
        for name, content in sorted(self.prompts.items()):
            (prompts_dir / name).write_text(content.rstrip() + "\n", encoding="utf-8")
        (prompts_dir / "few_shots.json").write_text(
            json.dumps([fs.model_dump(mode="json") for fs in self.few_shots], indent=2) + "\n",
            encoding="utf-8",
        )
        (root / "domain_config.yaml").write_text(
            yaml.safe_dump(self.domain_config, sort_keys=False),
            encoding="utf-8",
        )

        # Protected policy & evaluator files (separated under policy/)
        verifiers_to_write = self.protected_policy.verifiers or self.verifiers
        (policy_dir / "verifiers.yaml").write_text(
            yaml.safe_dump(
                {"verifiers": [v.model_dump(mode="json") for v in verifiers_to_write]},
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        (policy_dir / "tool_policy.yaml").write_text(
            yaml.safe_dump(
                {
                    "tools": {
                        name: tp.model_dump(mode="json")
                        for name, tp in sorted(self.protected_policy.tool_policies.items())
                    }
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        (policy_dir / "gate_policy.yaml").write_text(
            yaml.safe_dump(
                self.protected_policy.gate_policy.model_dump(mode="json"),
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        return root


# ---------------------------------------------------------------------------
# Execution & Verification Telemetry
# ---------------------------------------------------------------------------


class UserContext(BaseModel):
    """Authenticated caller identity and RBAC claims propagated end-to-end."""

    user_id: str = "anonymous"
    roles: list[str] = Field(default_factory=lambda: ["internal"])
    attributes: dict[str, Any] = Field(default_factory=dict)


class ToolCallRecord(BaseModel):
    """Structured record of a tool invocation (read-only or mutating)."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str | None = None
    mutating: bool = False
    risk_level: Literal["low", "medium", "high"] = "low"
    required_roles: list[str] = Field(default_factory=list)
    output: Any = None
    blocked: bool = False
    hitl_escalated: bool = False
    approval_id: str | None = None
    reason_code: str | None = None
    error: str | None = None
    latency_ms: float = 0.0


class TrajectoryStep(BaseModel):
    """Single step in an agent's reasoning/execution trajectory."""

    step_index: int
    kind: Literal[
        "thought",
        "tool_call",
        "tool_result",
        "gate_check",
        "revision",
        "final_output",
    ]
    content: Any
    timestamp: str = Field(default_factory=utc_now_iso)


class ExecutionBundle(BaseModel):
    """Canonical execution artifact graded by VerifierEngine (Online & Offline)."""

    schema_version: str = Field(default=CURRENT_SCHEMA_VERSION)
    trace_id: str = Field(default_factory=lambda: str(uuid4()))

    @field_validator("schema_version")
    @classmethod
    def _validate_sv(cls, v: str) -> str:
        return validate_schema_version(v)
    timestamp: str = Field(default_factory=utc_now_iso)
    agent_id: str
    agent_version: str
    tenant_id: str = "default"
    session_id: str | None = None
    turn_index: int = 0
    source_system: str | None = None
    source_trace_id: str | None = None
    source_file_digest: str | None = None
    environment: EnvironmentMode = "production"
    task_id: str | None = None
    task_input: str
    user_context: UserContext = Field(default_factory=UserContext)
    trajectory: list[TrajectoryStep] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    pending_tool_call: ToolCallRecord | None = None
    output: str = ""
    final_env_state: dict[str, Any] = Field(default_factory=dict)
    domain_artifacts: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0
    token_usage: dict[str, int] = Field(default_factory=dict)
    cost_usd: float = 0.0
    retry_count: int = 0
    fallback_triggered: bool = False
    hitl_escalated: bool = False
    assurance_level: AssuranceLevel = "full"
    degraded_reasons: list[str] = Field(default_factory=list)


class VerifierResult(BaseModel):
    """Normalized [0.0, 1.0] verdict and explanation from a single Verifier."""

    verifier_id: str
    mode: VerifierMode = "async_post"
    score: float = Field(ge=0.0, le=1.0)
    passed: bool
    explanation: str
    reason_code: str | None = None
    latency_ms: float = 0.0
    skipped: bool = False
    not_evaluatable: bool = False
    timed_out: bool = False
    errored: bool = False
    weight: float = 0.0
    threshold: float = 0.0
    cost_usd: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvaluationRecord(BaseModel):
    """Aggregated evaluation record for a trace at a specific execution stage."""

    eval_id: str = Field(default_factory=lambda: str(uuid4()))
    trace_id: str
    agent_id: str
    agent_version: str
    timestamp: str = Field(default_factory=utc_now_iso)
    stage: Literal["pre_action", "pre_delivery", "async_post", "offline_full"]
    results: list[VerifierResult] = Field(default_factory=list)
    cumulative_reward: float = Field(ge=0.0, le=1.0)
    active_weight_sum: float = 0.0
    alerts: list[str] = Field(default_factory=list)
    passed_all_blocking: bool = True
    assurance_level: AssuranceLevel = "full"
    degraded_reasons: list[str] = Field(default_factory=list)
    has_verifier_errors: bool = False
    # Provenance metadata (Wave 3 Item 11)
    bundle_digest: str = ""
    evaluator_digest: str = ""
    judge_models: list[str] = Field(default_factory=list)
    judge_prompt_hash: str = ""
    git_sha: str = ""
    # Idempotency key for crash-safe durable workers (Phase 4 Wave C — C2)
    idempotency_key: str | None = None


class HITLApprovalRecord(BaseModel):
    """First-class HITL approval workflow record enforcing four-eyes & idempotent execution."""

    approval_id: str = Field(default_factory=lambda: str(uuid4()))
    trace_id: str
    agent_id: str
    agent_version: str
    requester_id: str
    requester_roles: list[str] = Field(default_factory=list)
    required_approver_roles: list[str] = Field(default_factory=list)
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str
    reason_code: str
    reason: str
    status: ApprovalStatus = "pending"
    created_at: str = Field(default_factory=utc_now_iso)
    expires_at: str | None = None
    decided_at: str | None = None
    decided_by: str | None = None
    decision_notes: str = ""
    executed_at: str | None = None
    execution_result: Any = None


class RegressionCandidate(BaseModel):
    """Online failure snapshot captured for promotion into the offline benchmark suite."""

    candidate_id: str = Field(default_factory=lambda: str(uuid4()))
    trace_id: str
    created_at: str = Field(default_factory=utc_now_iso)
    agent_id: str
    agent_version: str
    task_input: str
    user_context: UserContext = Field(default_factory=UserContext)
    trajectory: list[TrajectoryStep] = Field(default_factory=list)
    output: str = ""
    final_env_state: dict[str, Any] = Field(default_factory=dict)
    domain_artifacts: dict[str, Any] = Field(default_factory=dict)
    cumulative_reward: float = 0.0
    failure_tags: list[str] = Field(default_factory=list)
    trigger_reason: str = ""
    review_status: Literal["pending_review", "approved", "rejected"] = "pending_review"
    reviewed_by: str | None = None
    reviewed_at: str | None = None
    review_notes: str = ""
    promoted_to_suite: bool = False


class CalibrationReviewEntry(BaseModel):
    """Single appended human calibration review (enables double-scoring & auditability)."""

    review_id: str = Field(default_factory=lambda: str(uuid4()))
    reviewer_id: str
    reviewed_at: str = Field(default_factory=utc_now_iso)
    human_scores: dict[str, float]
    reviewer_notes: str = ""


class CalibrationAuditItem(BaseModel):
    """5-10% sampled production evaluation queued for human judge calibration."""

    audit_id: str = Field(default_factory=lambda: str(uuid4()))
    trace_id: str
    eval_id: str
    sampled_at: str = Field(default_factory=utc_now_iso)
    agent_id: str
    agent_version: str
    task_input: str
    output: str
    verifier_results: list[VerifierResult] = Field(default_factory=list)
    reviews: list[CalibrationReviewEntry] = Field(default_factory=list)
    human_scores: dict[str, float] | None = None
    reviewer_notes: str | None = None
    status: Literal["pending", "reviewed"] = "pending"
    # Wave D1: dual sampling stream tracking (reported separately)
    sampling_stream: Literal["uniform", "stratified"] = "uniform"
    sampling_reason: str = "uniform_random"


class AuditChainVerification(BaseModel):
    """Result of cryptographic verification of the hash-chained audit trail."""

    valid: bool
    db_events: int = 0
    jsonl_events: int = 0
    first_invalid_seq: int | None = None
    errors: list[str] = Field(default_factory=list)


class RetentionPolicy(BaseModel):
    """Per-environment data retention windows in days (audit_events are never purged)."""

    production_days: int = Field(default=90, ge=1, le=3650)
    offline_eval_days: int = Field(default=30, ge=1, le=3650)
    staging_days: int = Field(default=14, ge=1, le=3650)


class RetentionReport(BaseModel):
    """Summary of expired operational records purged by retention policy."""

    traces_purged: int = 0
    evaluations_purged: int = 0
    regressions_purged: int = 0
    calibrations_purged: int = 0
    executed_at: str = Field(default_factory=utc_now_iso)


class ErasureReport(BaseModel):
    """Summary of per-user GDPR erasure (preserves hash-chained audit_events intact)."""

    user_id_hash: str
    traces_erased: int = 0
    evaluations_erased: int = 0
    regressions_erased: int = 0
    calibrations_erased: int = 0
    audit_chain_intact: bool = True
    executed_at: str = Field(default_factory=utc_now_iso)


class MigrationReport(BaseModel):
    """Summary of SQLite -> Postgres store migration including end-to-end chain verification."""

    tenant_id: str = "default"
    trace_revisions_migrated: int = 0
    evaluations_migrated: int = 0
    regressions_migrated: int = 0
    calibrations_migrated: int = 0
    calibration_reviews_migrated: int = 0
    approvals_migrated: int = 0
    aa_calibrations_migrated: int = 0
    audit_events_migrated: int = 0
    target_chain_valid: bool = False


# ---------------------------------------------------------------------------
# Offline Benchmark & Fixer Loop Schemas
# ---------------------------------------------------------------------------


class BenchmarkTask(BaseModel):
    """Single task entry loaded from train.jsonl or val.jsonl."""

    id: str
    query: str
    category: str = "general"
    user_context: UserContext = Field(default_factory=UserContext)
    seed_config: dict[str, Any] = Field(default_factory=dict)
    expected: dict[str, Any] = Field(default_factory=dict)


class TrialResult(BaseModel):
    """Single trial execution inside N=3 variance-aware benchmarking."""

    task_id: str
    trial_index: int
    trace_id: str
    cumulative_reward: float
    latency_ms: float
    cost_usd: float
    token_count: int
    verifier_scores: dict[str, float] = Field(default_factory=dict)
    blocking_passed: bool = True
    failed_verifiers: list[str] = Field(default_factory=list)
    explanations: dict[str, str] = Field(default_factory=dict)
    invalidated: bool = False
    invalidation_reason: str | None = None


class TaskVarianceStats(BaseModel):
    """Mean, minimum (worst-case), and variance across N trials for one task."""

    task_id: str
    category: str
    trials: list[TrialResult]
    mean_reward: float
    min_reward: float
    variance_reward: float
    mean_latency_ms: float
    mean_cost_usd: float
    mean_tokens: float


class AACalibrationRecord(BaseModel):
    """Measured A/A noise floor for a given (agent_id, evaluator_digest, judge_model)."""

    calibration_key: str
    agent_id: str
    evaluator_digest: str
    judge_model: str
    tasks_evaluated: int
    trials_per_task: int
    mean_delta_aa: float
    bootstrap_se_aa: float
    noise_floor: float
    created_at: str = Field(default_factory=utc_now_iso)


class BenchmarkReport(BaseModel):
    """Complete offline evaluation report across a dataset suite (Train or Validation)."""

    suite_name: str
    agent_id: str
    agent_version: str
    trials_per_task: int
    bundle_digest: str = ""
    evaluator_digest: str = ""
    judge_models: list[str] = Field(default_factory=list)
    judge_prompt_hash: str = ""
    dataset_hash: str = ""
    git_sha: str = ""
    timestamp: str = Field(default_factory=utc_now_iso)
    task_stats: list[TaskVarianceStats] = Field(default_factory=list)
    mean_reward: float = 0.0
    min_reward: float = 0.0
    mean_variance: float = 0.0
    mean_latency_ms: float = 0.0
    mean_cost_usd: float = 0.0
    mean_tokens: float = 0.0
    invalidated_trials: int = 0
    per_verifier_mean: dict[str, float] = Field(default_factory=dict)
    per_verifier_min: dict[str, float] = Field(default_factory=dict)
    verifier_activation_rates: dict[str, float] = Field(default_factory=dict)


class FailureCluster(BaseModel):
    """Grouped low-scoring trajectories sharing a dominant failure mode."""

    cluster_id: str = ""
    failure_mode: str
    verifier_id: str
    affected_trace_ids: list[str]
    affected_task_ids: list[str]
    mean_score: float
    sample_explanations: list[str] = Field(default_factory=list)


class PatchAction(BaseModel):
    """Single schema-validated patch invoked by the Fixer Agent."""

    tool_name: str
    arguments: dict[str, Any]
    target_trace_ids: list[str] = Field(default_factory=list)
    rationale: str = ""
    applied: bool = False
    requires_human_review: bool = False
    summary: str = ""


class PromotionDecision(BaseModel):
    """Statistical Gate v2 three-outcome verdict (promote | reject | inconclusive)."""

    verdict: PromotionVerdict = "reject"
    promoted: bool = False
    baseline_version: str
    candidate_version: str
    baseline_val_reward: float
    candidate_val_reward: float
    reward_delta: float
    min_required_gain: float
    effective_min_gain: float = 0.03
    aa_noise_floor: float = 0.0
    ci_lower_90: float = 0.0
    ci_upper_90: float = 0.0
    bootstrap_se: float = 0.0
    paired_task_count: int = 0
    min_tasks_required: int = 15
    invalid_trial_rate: float = 0.0
    validity_status: ValidityStatus = "valid"
    power_status: PowerStatus = "adequate"
    requires_human_override: bool = False
    needs_override: bool = False
    requires_human_review: bool = False
    tampering_detected: bool = False
    judge_unverified: bool = False
    judge_unverified_verifiers: list[str] = Field(default_factory=list)
    baseline_evaluator_digest: str = ""
    candidate_evaluator_digest: str = ""
    blocking_regressions: list[str] = Field(default_factory=list)
    relative_verifier_regressions: list[str] = Field(default_factory=list)
    activation_rates_baseline: dict[str, float] = Field(default_factory=dict)
    activation_rates_candidate: dict[str, float] = Field(default_factory=dict)
    composition_shift_verifiers: list[str] = Field(default_factory=list)
    common_verifier_reward_delta: float | None = None
    latency_change_pct: float = 0.0
    cost_change_pct: float = 0.0
    reasons: list[str] = Field(default_factory=list)


class FixerRunReport(BaseModel):
    """Auditable end-to-end record of a Six-Step Fixer Optimization Loop run."""

    run_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: str = Field(default_factory=utc_now_iso)
    baseline_version: str
    candidate_version: str
    promoted_version: str | None = None
    candidate_dir: str | None = None
    baseline_bundle_digest: str = ""
    candidate_bundle_digest: str = ""
    evaluator_digest: str = ""
    judge_models: list[str] = Field(default_factory=list)
    judge_prompt_hash: str = ""
    train_dataset_hash: str = ""
    val_dataset_hash: str = ""
    git_sha: str = ""
    interleaving_seed: int | None = None
    train_baseline: BenchmarkReport
    failure_clusters: list[FailureCluster] = Field(default_factory=list)
    patches_applied: list[PatchAction] = Field(default_factory=list)
    val_baseline: BenchmarkReport
    val_candidate: BenchmarkReport
    promotion: PromotionDecision
    git_branch: str | None = None
    git_diff: str = ""
    audit_report_path: str | None = None


JobStatus = Literal["queued", "running", "succeeded", "failed", "dead_letter"]
JobType = Literal["stage2_grade", "benchmark_run", "fixer_run"]


class JobRecord(BaseModel):
    """Durable background job record (Phase 4 Wave C — C1/C2/C3).

    Carries ONLY IDs and scalar metadata — NEVER raw user text or PII payloads.
    """

    job_id: str = Field(default_factory=lambda: str(uuid4()))
    tenant_id: str = "default"
    job_type: str
    ref_id: str
    idempotency_key: str
    status: JobStatus = "queued"
    attempts: int = 0
    max_attempts: int = Field(default=3, ge=1, le=20)
    next_run_at: str = Field(default_factory=utc_now_iso)
    lease_expires_at: str | None = None
    worker_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    checkpoint_path: str | None = None
    result_summary: dict[str, Any] | None = None
    last_error: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class MAETrendPoint(BaseModel):
    """Single chronological bucket in a verifier's calibration MAE trend."""

    bucket: str
    mae: float
    n_labels: int


class VerifierCalibrationMetrics(BaseModel):
    """Per-verifier calibration health with bootstrap CI, weighted kappa & D2 gate status."""

    verifier_id: str
    stream: Literal["uniform", "stratified", "overall"] = "uniform"
    n_labels: int = 0
    mae: float | None = None
    mae_display: str = ""
    mae_ci_lower: float | None = None
    mae_ci_upper: float | None = None
    exact_match_rate: float | None = None
    n_double_scored: int = 0
    weighted_kappa: float | None = None
    trend: list[MAETrendPoint] = Field(default_factory=list)
    judge_unverified: bool = False
    unverified_reason: str = ""


class CalibrationAnalyticsReport(BaseModel):
    """Dual-stream calibration workbench analytics report (Phase 4 Wave D — D1/D2)."""

    mae_tolerance: float = 0.20
    min_labels: int = 10
    total_items: int = 0
    pending_items: int = 0
    reviewed_items: int = 0
    uniform_items: int = 0
    stratified_items: int = 0
    double_scored_items: int = 0
    uniform_stream: dict[str, VerifierCalibrationMetrics] = Field(default_factory=dict)
    stratified_stream: dict[str, VerifierCalibrationMetrics] = Field(default_factory=dict)
    overall: dict[str, VerifierCalibrationMetrics] = Field(default_factory=dict)
    unverified_verifiers: list[str] = Field(default_factory=list)


class ApprovalMetrics(BaseModel):
    """HITL approval queue health & approval-latency metrics (Phase 4 Wave D — D4)."""

    pending: int = 0
    approved: int = 0
    rejected: int = 0
    expired: int = 0
    executed: int = 0
    mean_approval_latency_seconds: float | None = None
    p95_approval_latency_seconds: float | None = None


class TracePageItem(BaseModel):
    """Single cursor-paginated trace row joined with latest eval & approval summary (no N+1)."""

    bundle: ExecutionBundle
    latest_eval: EvaluationRecord | None = None
    has_verifier_errors: bool = False
    pending_approvals: int = 0
    total_approvals: int = 0


class TracePageResponse(BaseModel):
    """Cursor-paginated trace query result (Phase 4 Wave D — D5)."""

    items: list[TracePageItem] = Field(default_factory=list)
    next_cursor: str | None = None
    has_more: bool = False
    total_count: int = 0


class DashboardCounts(BaseModel):
    """Pure SQL COUNT(*) summary for Control Plane KPIs (zero row loading)."""

    traces_count: int = 0
    degraded_traces_count: int = 0
    verifier_error_traces_count: int = 0
    pending_regressions: int = 0
    pending_calibrations: int = 0
    pending_approvals: int = 0


# ---------------------------------------------------------------------------
# Phase 5: Interoperability (WS1) & Fault Attribution (WS2) Schemas
# ---------------------------------------------------------------------------

CapabilityLevel = Literal["L0", "L1", "L2", "L3", "L4"]
AttributionCause = Literal[
    "INSTRUCTION",
    "RETRIEVAL",
    "TOOL",
    "ENVIRONMENT",
    "MODEL",
    "JUDGE",
    "SPEC",
    "UNKNOWN",
]
AttributionMethod = Literal["deterministic", "counterfactual", "llm", "human"]

ATTRIBUTABLE_NON_AGENT_CAUSES: frozenset[str] = frozenset({"ENVIRONMENT", "JUDGE", "SPEC"})


class AttributionCandidate(BaseModel):
    """Single ranked cause candidate with evidence pointers for a failing trace."""

    cause: AttributionCause
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_pointers: list[str] = Field(default_factory=list)
    method: AttributionMethod = "deterministic"
    rationale: str = ""


class AttributionRecord(BaseModel):
    """Persisted fault-attribution verdict before any Fixer proposal runs (R2.1–R2.7)."""

    attribution_id: str = Field(default_factory=lambda: str(uuid4()))
    tenant_id: str = "default"
    trace_id: str
    session_id: str | None = None
    turn_index: int = 0
    agent_id: str
    agent_version: str
    primary_cause: AttributionCause = "UNKNOWN"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    candidates: list[AttributionCandidate] = Field(default_factory=list)
    method_used: AttributionMethod = "deterministic"
    excluded_from_fixer: bool = False
    excluded_from_reward: bool = False
    human_triage_required: bool = False
    judge_unverified_discount_applied: bool = False
    budget_exceeded: bool = False
    disagreement_history_cited: list[str] = Field(default_factory=list)
    actor_id: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)


class IngestFidelityReport(BaseModel):
    """Per-source mapping fidelity & unmapped attribute summary (R1.2)."""

    source_system: str
    profile_name: str
    profile_version: str = "1.0"
    semconv_version: str = "1.29.0"
    unprofiled: bool = False
    redaction_rules_version: str = "2026.12.1"
    total_traces: int = 0
    total_spans: int = 0
    required_fields_present: int = 0
    required_fields_total: int = 0
    fidelity_score: float = Field(default=0.0, ge=0.0, le=1.0)
    unmapped_attribute_counts: dict[str, int] = Field(default_factory=dict)
    zero_match_extraction_rules: list[str] = Field(default_factory=list)
    redacted_attribute_count: int = 0
    dropped_disallowed_attributes: int = 0


class AgentCapabilityReport(BaseModel):
    """Assessed L0–L4 capability level and active/disabled features per agent (R1.9)."""

    agent_id: str
    capability_level: CapabilityLevel
    has_traces: bool = False
    has_verifier_specs: bool = False
    has_bundle_repo: bool = False
    has_environment_adapter: bool = False
    has_datasets: bool = False
    has_routing_integration: bool = False
    enabled_features: list[str] = Field(default_factory=list)
    disabled_features: dict[str, str] = Field(default_factory=dict)
