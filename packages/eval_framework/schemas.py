"""Core domain-agnostic schemas for the Enterprise Self-Healing Agentic Platform.

Zero RAG-specific logic lives here; domain agents attach domain-specific data
through `AgentBundle.domain_config` and `ExecutionBundle.domain_artifacts`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import yaml
from pydantic import BaseModel, Field

ExecutionProfileMode = Literal["interactive", "async_batch"]
VerifierMode = Literal["pre_action", "pre_delivery", "async_post"]
VerifierKind = Literal["deterministic", "fast_llm", "cross_model_llm"]
EnvironmentMode = Literal["production", "offline_eval"]
FailMode = Literal["fail_closed", "degrade", "fail_open"]
AssuranceLevel = Literal["full", "degraded", "failed_closed"]
ApprovalStatus = Literal["pending", "approved", "rejected", "expired"]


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
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1024, ge=64, le=16384)
    enforce_cross_model_isolation: bool = True


class VerifierSpec(BaseModel):
    """Declarative verifier specification stored in verifiers.yaml."""

    verifier_id: str
    mode: VerifierMode
    kind: VerifierKind
    weight: float = Field(ge=0.0, le=10.0)
    threshold: float = Field(ge=0.0, le=1.0)
    enabled: bool = True
    on_error: FailMode = "fail_closed"
    on_timeout: FailMode = "fail_closed"
    paired_with: str | None = None
    activation_expression: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class FewShotExample(BaseModel):
    """Structured few-shot trajectory stored in prompts/few_shots.json."""

    id: str = Field(default_factory=lambda: f"fs_{uuid4().hex[:8]}")
    input: str
    ideal_trajectory: dict[str, Any] | str
    notes: str = ""


class AgentManifest(BaseModel):
    """Top-level manifest.yaml for an immutable Agent Bundle."""

    agent_id: str
    version: str
    description: str = ""
    execution_profile: ExecutionProfileConfig = Field(default_factory=ExecutionProfileConfig)
    model_routing: ModelRoutingConfig
    prompt_max_tokens: int = Field(default=2000, ge=100, le=32000)
    regression_reward_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    promotion_min_reward_gain: float = Field(default=0.03, ge=0.0, le=1.0)
    calibration_sample_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    tool_schemas: dict[str, dict[str, Any]] = Field(default_factory=dict)


class AgentBundle(BaseModel):
    """Immutable, Git-tracked Agent Bundle (/versions/vN/)."""

    manifest: AgentManifest
    prompts: dict[str, str] = Field(default_factory=dict)
    few_shots: list[FewShotExample] = Field(default_factory=list)
    domain_config: dict[str, Any] = Field(default_factory=dict)
    verifiers: list[VerifierSpec] = Field(default_factory=list)
    bundle_dir: Path | None = None

    @classmethod
    def from_dir(cls, bundle_dir: Path | str) -> AgentBundle:
        root = Path(bundle_dir)
        manifest_path = root / "manifest.yaml"
        if not manifest_path.exists():
            raise FileNotFoundError(f"AgentBundle manifest.yaml not found at {manifest_path}")

        manifest = AgentManifest.model_validate(
            yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        )

        prompts_dir = root / "prompts"
        prompts: dict[str, str] = {}
        few_shots: list[FewShotExample] = []
        if prompts_dir.exists():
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

        verifiers_path = root / "verifiers.yaml"
        verifiers: list[VerifierSpec] = []
        if verifiers_path.exists():
            raw_v = yaml.safe_load(verifiers_path.read_text(encoding="utf-8")) or {}
            v_list = raw_v.get("verifiers", raw_v) if isinstance(raw_v, dict) else raw_v
            verifiers = [VerifierSpec.model_validate(item) for item in v_list]

        return cls(
            manifest=manifest,
            prompts=prompts,
            few_shots=few_shots,
            domain_config=domain_config,
            verifiers=verifiers,
            bundle_dir=root,
        )

    def save_to_dir(self, target_dir: Path | str) -> Path:
        root = Path(target_dir)
        prompts_dir = root / "prompts"
        prompts_dir.mkdir(parents=True, exist_ok=True)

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
        (root / "verifiers.yaml").write_text(
            yaml.safe_dump(
                {"verifiers": [v.model_dump(mode="json") for v in self.verifiers]},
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

    trace_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: str = Field(default_factory=utc_now_iso)
    agent_id: str
    agent_version: str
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


class HITLApprovalRecord(BaseModel):
    """First-class HITL approval workflow record enforcing four-eyes & idempotent execution."""

    approval_id: str = Field(default_factory=lambda: str(uuid4()))
    trace_id: str
    agent_id: str
    agent_version: str
    requester_id: str
    requester_roles: list[str] = Field(default_factory=list)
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
    promoted_to_suite: bool = False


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
    human_scores: dict[str, float] | None = None
    reviewer_notes: str | None = None
    status: Literal["pending", "reviewed"] = "pending"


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


class BenchmarkReport(BaseModel):
    """Complete offline evaluation report across a dataset suite (Train or Validation)."""

    suite_name: str
    agent_id: str
    agent_version: str
    trials_per_task: int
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


class FailureCluster(BaseModel):
    """Grouped low-scoring trajectories sharing a dominant failure mode."""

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
    summary: str = ""


class PromotionDecision(BaseModel):
    """Outcome of the automated Promotion Gate comparing vN+1 vs vN on Validation."""

    promoted: bool
    baseline_version: str
    candidate_version: str
    baseline_val_reward: float
    candidate_val_reward: float
    reward_delta: float
    min_required_gain: float
    blocking_regressions: list[str] = Field(default_factory=list)
    latency_change_pct: float = 0.0
    cost_change_pct: float = 0.0
    reasons: list[str] = Field(default_factory=list)


class FixerRunReport(BaseModel):
    """Auditable end-to-end record of a Six-Step Fixer Optimization Loop run."""

    run_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: str = Field(default_factory=utc_now_iso)
    baseline_version: str
    candidate_version: str
    train_baseline: BenchmarkReport
    failure_clusters: list[FailureCluster] = Field(default_factory=list)
    patches_applied: list[PatchAction] = Field(default_factory=list)
    val_baseline: BenchmarkReport
    val_candidate: BenchmarkReport
    promotion: PromotionDecision
    git_branch: str | None = None
    git_diff: str = ""
    audit_report_path: str | None = None
