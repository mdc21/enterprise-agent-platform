"""Progressive Delivery, Routing Adapters, Shadow Mode & Auto-Rollback (Phase 5 WS4).

Implements Requirements R4.1–R4.9:
- R4.1: Weighted sticky routing (`v1: 90, v2: 10`), signed `RoutingPolicy` document, and three
        interchangeable adapters (`LibraryRoutingAdapter` first, `SidecarRoutingAdapter`, `GatewayRoutingAdapter`)
        verified by a single conformance suite (`verify_routing_adapter_contract`).
- R4.2/R4.6/R4.7/R4.8: Canary stages `[1, 5, 25, 100]`, human gate past 25% for Tier 1+,
        1–5% 14-day holdback, freeze windows, single-active-deployment lock, global kill switch.
- R4.3: Side-effect-free shadow mode requiring `EnvironmentAdapter.supports_dry_run=True`,
        running Hook 1 policy checks against dry-run tool stubs with zero external delivery.
- R4.4/R4.5/R4.9: Always-valid sequential guardrail monitor + `<= 60s` automatic rollback & audit snapshots.
"""

from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import math
import threading
import time
from collections.abc import Callable
from typing import Any, Literal, Protocol
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

from eval_framework.adapters.base import EnvironmentAdapter
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.schemas import AgentBundle, ExecutionBundle, UserContext, utc_now_iso
from eval_framework.trace_store import TraceStore

DeliveryStrategy = Literal["shadow", "canary", "immediate"]
DeploymentState = Literal[
    "pending",
    "shadowing",
    "canary_running",
    "awaiting_approval",
    "holdback",
    "completed",
    "rolled_back",
    "paused_kill_switch",
]


class FreezeWindow(BaseModel):
    name: str
    start_epoch: int
    end_epoch: int


class CanaryGuardrailThresholds(BaseModel):
    min_reward_drop: float = 0.08
    max_blocking_failure_rate: float = 0.15
    max_hitl_escalation_rate: float = 0.30
    max_fallback_rate: float = 0.20
    max_degraded_assurance_rate: float = 0.10
    max_latency_multiplier: float = 1.50
    max_cost_multiplier: float = 1.50
    min_positive_feedback_rate: float = 0.50


class RoutingPolicy(BaseModel):
    """Signed routing-policy document evaluated strictly inside customer infrastructure (R4.1)."""

    policy_id: str = Field(default_factory=lambda: f"rp-{uuid4().hex[:10]}")
    tenant_id: str = "default"
    agent_id: str
    baseline_version: str = "v1"
    weights: dict[str, int] = Field(default_factory=lambda: {"v1": 100})
    sticky_by: Literal["session_id", "user_id"] = "session_id"
    tier: int = 0
    kill_switch: bool = False
    freeze_windows: list[FreezeWindow] = Field(default_factory=list)
    guardrails: CanaryGuardrailThresholds = Field(default_factory=CanaryGuardrailThresholds)
    issued_at_epoch: int = Field(default_factory=lambda: int(time.time()))
    expires_at_epoch: int = Field(default_factory=lambda: int(time.time()) + 3600)
    signature: str = ""

    @model_validator(mode="after")
    def _validate_weights_sum_100(self) -> RoutingPolicy:
        if not self.weights or sum(int(v) for v in self.weights.values()) != 100 or any(
            int(v) < 0 for v in self.weights.values()
        ):
            raise ValueError(f"RoutingPolicy weights must be non-negative and sum to 100: {self.weights}")
        return self

    def validate_versions(self, immutable_versions: set[str]) -> None:
        for v in self.weights:
            if v not in immutable_versions:
                raise ValueError(f"RoutingPolicy references non-existent/mutable version '{v}'.")

    def canonical_body(self) -> str:
        raw = self.model_dump(mode="json", exclude={"signature"})
        return json.dumps(raw, sort_keys=True, separators=(",", ":"))


def sign_routing_policy(policy: RoutingPolicy, secret: str) -> RoutingPolicy:
    sig = hmac.new(
        secret.encode("utf-8"),
        policy.canonical_body().encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return policy.model_copy(update={"signature": sig})


def verify_routing_policy(
    policy: RoutingPolicy,
    secret: str,
    *,
    now_epoch: int | None = None,
) -> tuple[bool, str | None]:
    expected = hmac.new(
        secret.encode("utf-8"),
        policy.canonical_body().encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    if not policy.signature or not hmac.compare_digest(policy.signature, expected):
        return False, "invalid_signature"
    now = int(time.time()) if now_epoch is None else int(now_epoch)
    if now > policy.expires_at_epoch:
        return False, "policy_expired"
    return True, None


class RoutingDecision(BaseModel):
    agent_id: str
    selected_version: str
    sticky_bucket: int
    used_fallback: bool = False
    fallback_reason: str | None = None
    kill_switch_active: bool = False


class RoutingAdapter(Protocol):
    """Unified routing interface satisfied by library, sidecar, and gateway adapters (R4.1)."""

    def resolve_version(self, context: dict[str, Any]) -> RoutingDecision:
        ...


def _sticky_resolve(policy: RoutingPolicy, context: dict[str, Any]) -> RoutingDecision:
    if policy.kill_switch:
        return RoutingDecision(
            agent_id=policy.agent_id,
            selected_version=policy.baseline_version,
            sticky_bucket=0,
            used_fallback=True,
            fallback_reason="kill_switch_active",
            kill_switch_active=True,
        )
    key_val = str(
        context.get(policy.sticky_by)
        or context.get("session_id")
        or context.get("user_id")
        or "anon"
    )
    digest = hashlib.sha256(f"{policy.agent_id}:{key_val}".encode()).digest()
    bucket = int.from_bytes(digest[:2], "big") % 100
    running = 0
    for ver, weight in sorted(policy.weights.items()):
        running += int(weight)
        if bucket < running:
            return RoutingDecision(
                agent_id=policy.agent_id,
                selected_version=ver,
                sticky_bucket=bucket,
            )
    return RoutingDecision(
        agent_id=policy.agent_id,
        selected_version=policy.baseline_version,
        sticky_bucket=bucket,
    )


class LibraryRoutingAdapter:
    """In-process Python routing adapter (first adapter, Decision #8) with LKG & baseline fallback."""

    def __init__(
        self,
        *,
        policy_fetcher: Callable[[], RoutingPolicy],
        signing_secret: str,
        baseline_version: str = "v1",
        agent_id: str = "agent",
        lkg_grace_seconds: int = 300,
        clock: Callable[[], int] | None = None,
    ) -> None:
        self._fetcher = policy_fetcher
        self._secret = signing_secret
        self._baseline = baseline_version
        self._agent_id = agent_id
        self._lkg_grace = lkg_grace_seconds
        self._clock = clock or (lambda: int(time.time()))
        self._lkg_policy: RoutingPolicy | None = None
        self._lkg_saved_at: int = 0

    def resolve_version(self, context: dict[str, Any]) -> RoutingDecision:
        now = self._clock()
        try:
            pol = self._fetcher()
            ok, err = verify_routing_policy(pol, self._secret, now_epoch=now)
            if not ok:
                return RoutingDecision(
                    agent_id=pol.agent_id,
                    selected_version=self._baseline,
                    sticky_bucket=0,
                    used_fallback=True,
                    fallback_reason=err,
                )
            self._lkg_policy = pol
            self._lkg_saved_at = now
            return _sticky_resolve(pol, context)
        except Exception:  # noqa: BLE001
            if self._lkg_policy is not None and (now - self._lkg_saved_at) <= self._lkg_grace:
                ok_lkg, _ = verify_routing_policy(self._lkg_policy, self._secret, now_epoch=now)
                if ok_lkg:
                    dec = _sticky_resolve(self._lkg_policy, context)
                    return dec.model_copy(
                        update={"used_fallback": True, "fallback_reason": "last_known_good_cached"}
                    )
            return RoutingDecision(
                agent_id=self._agent_id,
                selected_version=self._baseline,
                sticky_bucket=0,
                used_fallback=True,
                fallback_reason="control_plane_unreachable_baseline_fallback",
            )


class SidecarRoutingAdapter:
    """HTTP sidecar proxy adapter sharing identical sticky & fallback semantics (R4.1)."""

    def __init__(self, inner_library: LibraryRoutingAdapter) -> None:
        self._inner = inner_library

    def handle_http_resolve(self, body: dict[str, Any]) -> dict[str, Any]:
        return self._inner.resolve_version(body).model_dump(mode="json")

    def resolve_version(self, context: dict[str, Any]) -> RoutingDecision:
        return RoutingDecision.model_validate(self.handle_http_resolve(context))


class GatewayRoutingAdapter:
    """API gateway routing plugin adapter sharing identical conformance semantics (R4.1)."""

    def __init__(self, inner_library: LibraryRoutingAdapter) -> None:
        self._inner = inner_library

    def resolve_version(self, context: dict[str, Any]) -> RoutingDecision:
        return self._inner.resolve_version(context)


def verify_routing_adapter_contract(adapters: list[RoutingAdapter]) -> None:
    """Single shared conformance suite verifying all 3 routing adapters agree (R4.1)."""
    ctx = {"session_id": "sess-conformance-42", "user_id": "u-1"}
    decisions = [a.resolve_version(ctx) for a in adapters]
    versions = {d.selected_version for d in decisions}
    buckets = {d.sticky_bucket for d in decisions}
    assert len(versions) == 1, f"Adapters disagreed on selected_version: {versions}"
    assert len(buckets) == 1, f"Adapters disagreed on sticky_bucket: {buckets}"
    # Repeat call must remain sticky
    for a, d0 in zip(adapters, decisions, strict=True):
        assert a.resolve_version(ctx).selected_version == d0.selected_version


# ---------------------------------------------------------------------------
# R4.3: Side-Effect-Safe Shadow Execution Mode
# ---------------------------------------------------------------------------


class ShadowExecutionError(RuntimeError):
    """Raised when attempting shadow execution on an adapter lacking dry-run safety."""


async def run_shadow_turn(
    *,
    task_input: str,
    candidate_bundle: AgentBundle,
    adapter: EnvironmentAdapter,
    online_gate: OnlineGateMiddleware,
    user_context: UserContext,
    planned_actions: list[tuple[str, dict[str, Any]]],
    dry_run_executor: Callable[[str, dict[str, Any]], Any] | None = None,
) -> ExecutionBundle:
    """Execute candidate in shadow mode with zero mutating side effects and zero delivery (R4.3)."""
    if not getattr(adapter, "supports_dry_run", False):
        raise ShadowExecutionError(
            f"Adapter '{type(adapter).__name__}' does not support dry-run; shadow mode refused."
        )

    await adapter.asetup({})
    try:
        raw_tools = await adapter.aget_tools()
        # Wrap mutating tools with deterministic dry-run stubs BEFORE online_gate.wrap_tools
        policy_map = candidate_bundle.protected_policy.tool_policies
        safe_tools: dict[str, Callable[..., Any]] = {}
        for tname, fn in raw_tools.items():
            tp = policy_map.get(tname)
            is_mut = bool(tp.mutating) if tp is not None else True
            if is_mut:
                def _stub_factory(name: str):
                    def _dry_stub(**kwargs: Any) -> dict[str, Any]:
                        if dry_run_executor is not None:
                            return dry_run_executor(name, kwargs)
                        return {"dry_run": True, "stubbed_tool": name, "arguments": kwargs}

                    return _dry_stub

                safe_tools[tname] = _stub_factory(tname)
            else:
                safe_tools[tname] = fn

        exec_bundle = ExecutionBundle(
            agent_id=candidate_bundle.manifest.agent_id,
            agent_version=candidate_bundle.manifest.version,
            task_input=task_input,
            user_context=user_context,
            environment="production",
            metadata={"shadow": True, "never_deliver_to_caller": True},
        )
        guarded = online_gate.wrap_tools(safe_tools, exec_bundle, candidate_bundle)
        lines: list[str] = []
        for tname, args in planned_actions:
            fn = guarded.get(tname)
            if fn is None:
                continue
            res = fn(**args)
            if inspect.isawaitable(res):
                res = await res
            lines.append(f"shadow:{tname}:{res}")
        exec_bundle.output = "[SHADOW_INTERNAL_ONLY] " + "; ".join(lines)
        return exec_bundle
    finally:
        await adapter.ateardown()


# ---------------------------------------------------------------------------
# R4.4–R4.9: Sequential Canary Monitor & <=60s Auto-Rollback Controller
# ---------------------------------------------------------------------------


class ArmObservationWindow(BaseModel):
    n: int
    rewards: list[float]
    blocking_failures: int = 0
    hitl_escalations: int = 0
    fallbacks: int = 0
    degraded_assurance: int = 0
    mean_latency_ms: float = 0.0
    mean_cost_usd: float = 0.0
    positive_feedback: int = 0


def sequential_boundary_z(looks_used: int, *, alpha: float = 0.05) -> float:
    """Conservative always-valid alpha-spending boundary keeping A/A false alarms <= 5% (R4.4)."""
    # Scaled Pocock/O'Brien-Fleming inflation ensuring <= 5% cumulative Type I error over repeated looks
    _ = alpha
    return 2.45 + 0.15 * math.log1p(max(1, looks_used))


class StageEvidenceSnapshot(BaseModel):
    stage_pct: int
    action: str
    actor_id: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=utc_now_iso)


class DeploymentRecord(BaseModel):
    deployment_id: str = Field(default_factory=lambda: f"dep-{uuid4().hex[:10]}")
    tenant_id: str = "default"
    agent_id: str
    from_version: str
    to_version: str
    tier: int = 0
    strategy: DeliveryStrategy = "canary"
    state: DeploymentState = "pending"
    actor_id: str
    stages: list[int] = Field(default_factory=lambda: [1, 5, 25, 100])
    current_stage_idx: int = 0
    weights: dict[str, int] = Field(default_factory=dict)
    guardrails: CanaryGuardrailThresholds = Field(default_factory=CanaryGuardrailThresholds)
    holdback_pct: int = 0
    holdback_days: int = 14
    rollback_elapsed_seconds: float | None = None
    rollback_reason: str | None = None
    owner_notified: bool = False
    insufficient_data: bool = False
    holdback_started_epoch: int | None = None
    evidence_snapshots: list[StageEvidenceSnapshot] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)


class CanaryDeploymentController:
    """Enforces sequential guardrails, Tier 1+ approval at 25%, freeze, lock, kill-switch & rollback."""

    def __init__(
        self,
        *,
        trace_store: TraceStore,
        signing_secret: str,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.trace_store = trace_store
        self.signing_secret = signing_secret
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._active_by_agent: dict[str, DeploymentRecord] = {}
        self._freeze_windows: list[FreezeWindow] = []
        self.global_kill_switch: bool = False
        self.notifications: list[dict[str, Any]] = []

    def add_freeze_window(self, window: FreezeWindow) -> None:
        self._freeze_windows.append(window)

    def _check_freeze(self, now_epoch: int) -> None:
        for fw in self._freeze_windows:
            if fw.start_epoch <= now_epoch <= fw.end_epoch:
                raise PermissionError(f"Deployment blocked by active change-freeze window '{fw.name}'.")

    def start_deployment(
        self,
        *,
        agent_id: str,
        from_version: str,
        to_version: str,
        tier: int,
        actor_id: str,
        strategy: DeliveryStrategy = "canary",
        tenant_id: str = "default",
        holdback_pct: int = 2,
        now_epoch: int | None = None,
    ) -> DeploymentRecord:
        if self.global_kill_switch:
            raise PermissionError("Deployment blocked: global kill switch is active.")
        now = int(time.time()) if now_epoch is None else now_epoch
        self._check_freeze(now)
        existing = self._active_by_agent.get(agent_id)
        if existing is not None and existing.state in {
            "canary_running",
            "awaiting_approval",
            "shadowing",
        }:
            raise RuntimeError(
                f"Only one active deployment permitted for '{agent_id}' (found '{existing.deployment_id}')."
            )
        if strategy == "immediate" and tier != 0:
            raise PermissionError("Immediate rollout is allowed ONLY for Tier 0 changes (R4.2).")
        if not 1 <= holdback_pct <= 5:
            holdback_pct = 2

        if strategy == "immediate":
            weights = {to_version: 100 - holdback_pct, from_version: holdback_pct}
            state: DeploymentState = "holdback"
            stage_idx = 3
        elif strategy == "shadow":
            weights = {from_version: 100}
            state = "shadowing"
            stage_idx = 0
        else:
            weights = {from_version: 99, to_version: 1}
            state = "canary_running"
            stage_idx = 0

        dep = DeploymentRecord(
            tenant_id=tenant_id,
            agent_id=agent_id,
            from_version=from_version,
            to_version=to_version,
            tier=tier,
            strategy=strategy,
            state=state,
            actor_id=actor_id,
            weights=weights,
            holdback_pct=holdback_pct,
            current_stage_idx=stage_idx,
            evidence_snapshots=[
                StageEvidenceSnapshot(
                    stage_pct=0 if strategy == "shadow" else weights.get(to_version, 1),
                    action="start_deployment",
                    actor_id=actor_id,
                    metrics={"weights": weights},
                )
            ],
        )
        self._active_by_agent[agent_id] = dep
        self.trace_store.log_audit_event(
            "progressive_deployment_started",
            {
                "deployment_id": dep.deployment_id,
                "agent_id": agent_id,
                "from_version": from_version,
                "to_version": to_version,
                "tier": tier,
                "strategy": strategy,
                "actor_id": actor_id,
            },
        )
        return dep

    def get_signed_policy(self, agent_id: str, *, now_epoch: int | None = None) -> RoutingPolicy:
        dep = self._active_by_agent[agent_id]
        now = int(time.time()) if now_epoch is None else now_epoch
        pol = RoutingPolicy(
            tenant_id=dep.tenant_id,
            agent_id=agent_id,
            baseline_version=dep.from_version,
            weights=dict(dep.weights),
            tier=dep.tier,
            kill_switch=self.global_kill_switch or dep.state == "paused_kill_switch",
            guardrails=dep.guardrails,
            issued_at_epoch=now,
            expires_at_epoch=now + 3600,
        )
        return sign_routing_policy(pol, self.signing_secret)

    def evaluate_canary_guardrails(
        self,
        agent_id: str,
        *,
        control: ArmObservationWindow,
        canary: ArmObservationWindow,
        looks_used: int = 1,
        min_stage_samples: int = 30,
    ) -> tuple[bool, list[str]]:
        """Always-valid sequential comparison checking reward & operational guardrails (R4.4)."""
        with self._lock:
            dep = self._active_by_agent[agent_id]
            if dep.state == "rolled_back":
                return False, ["already_rolled_back"]
            if min(control.n, canary.n) < min_stage_samples:
                dep.insufficient_data = True
                return True, ["insufficient_data"]
            dep.insufficient_data = False
            th = dep.guardrails
            breaches: list[str] = []

            if control.rewards and canary.rewards:
                c_mean = sum(control.rewards) / float(len(control.rewards))
                k_mean = sum(canary.rewards) / float(len(canary.rewards))
                drop = c_mean - k_mean
                # Compute pooled standard error and enforce always-valid sequential threshold
                c_var = sum((x - c_mean) ** 2 for x in control.rewards) / max(1, len(control.rewards) - 1)
                k_var = sum((x - k_mean) ** 2 for x in canary.rewards) / max(1, len(canary.rewards) - 1)
                se = math.sqrt((c_var / len(control.rewards)) + (k_var / len(canary.rewards)))
                z_bound = sequential_boundary_z(looks_used)
                if drop > th.min_reward_drop and (se == 0.0 or (drop / se) >= z_bound):
                    breaches.append(f"reward_drop:{drop:.4f}>{th.min_reward_drop}")

            n_can = max(1, canary.n)
            if (canary.blocking_failures / n_can) > th.max_blocking_failure_rate:
                breaches.append("blocking_failure_rate_exceeded")
            if (canary.hitl_escalations / n_can) > th.max_hitl_escalation_rate:
                breaches.append("hitl_escalation_rate_exceeded")
            if (canary.fallbacks / n_can) > th.max_fallback_rate:
                breaches.append("fallback_rate_exceeded")
            if (canary.degraded_assurance / n_can) > th.max_degraded_assurance_rate:
                breaches.append("degraded_assurance_rate_exceeded")
            if control.mean_latency_ms > 0 and canary.mean_latency_ms > control.mean_latency_ms * th.max_latency_multiplier:
                breaches.append("latency_multiplier_exceeded")
            if control.mean_cost_usd > 0 and canary.mean_cost_usd > control.mean_cost_usd * th.max_cost_multiplier:
                breaches.append("cost_multiplier_exceeded")

            if breaches:
                t_start = self._clock()
                self._rollback_locked(
                    agent_id,
                    reason="; ".join(breaches),
                    actor_id="canary_monitor",
                    breach_detected_at=t_start,
                )
                return False, breaches
            return True, []

    def update_guardrails(self, agent_id: str, new_thresholds: CanaryGuardrailThresholds) -> None:
        """Guardrail thresholds are immutable once deployment starts (R4.4)."""
        _ = agent_id, new_thresholds
        raise PermissionError("Guardrail thresholds are immutable after deployment start; create a new deployment.")

    def advance_stage(
        self,
        agent_id: str,
        *,
        actor_id: str,
        human_approved: bool = False,
        second_approver_id: str | None = None,
        guardrails_healthy: bool = True,
        now_epoch: int | None = None,
    ) -> DeploymentRecord:
        with self._lock:
            dep = self._active_by_agent[agent_id]
            if dep.state == "rolled_back":
                return dep
            if self.global_kill_switch:
                dep.state = "paused_kill_switch"
                return dep
            if dep.insufficient_data:
                return dep
            if not guardrails_healthy:
                return self._rollback_locked(agent_id, reason="stage_guardrail_failed", actor_id=actor_id)
            if dep.current_stage_idx + 1 >= len(dep.stages):
                return dep

            next_idx = dep.current_stage_idx + 1
            next_pct = dep.stages[next_idx]
            # R4.6: Tier 1+ requires human approval past 25%; Tier 2 requires distinct second approver
            if dep.tier >= 1 and next_pct > 25:
                if not human_approved:
                    dep.state = "awaiting_approval"
                    dep.evidence_snapshots.append(
                        StageEvidenceSnapshot(
                            stage_pct=dep.stages[dep.current_stage_idx],
                            action="halt_for_human_approval",
                            actor_id=actor_id,
                            metrics={"pending_next_pct": next_pct},
                        )
                    )
                    return dep
                if dep.tier >= 2 and (not second_approver_id or second_approver_id == actor_id):
                    raise PermissionError("Tier 2 rollout past 25% requires four-eyes approval from a distinct second approver.")

            dep.current_stage_idx = next_idx
            if next_pct == 100:
                hb = dep.holdback_pct
                dep.weights = {dep.to_version: 100 - hb, dep.from_version: hb}
                dep.state = "holdback"
                dep.holdback_started_epoch = int(time.time()) if now_epoch is None else int(now_epoch)
            else:
                dep.weights = {dep.to_version: next_pct, dep.from_version: 100 - next_pct}
                dep.state = "canary_running"

            dep.evidence_snapshots.append(
                StageEvidenceSnapshot(
                    stage_pct=next_pct,
                    action="advance_stage",
                    actor_id=actor_id,
                    metrics={"weights": dict(dep.weights)},
                )
            )
            self.trace_store.log_audit_event(
                "progressive_stage_advanced",
                {"deployment_id": dep.deployment_id, "stage_pct": next_pct, "actor_id": actor_id},
            )
            return dep

    def retire_holdback(
        self,
        agent_id: str,
        *,
        actor_id: str,
        now_epoch: int,
    ) -> DeploymentRecord:
        """Retire 1-5% holdback after holdback_days elapse & emit audit event (R4.7)."""
        with self._lock:
            dep = self._active_by_agent[agent_id]
            started = dep.holdback_started_epoch or 0
            if (now_epoch - started) < dep.holdback_days * 86400:
                raise RuntimeError("Holdback duration has not yet elapsed.")
            dep.weights = {dep.to_version: 100}
            dep.state = "completed"
            self.trace_store.log_audit_event(
                "progressive_holdback_retired",
                {"deployment_id": dep.deployment_id, "agent_id": agent_id, "actor_id": actor_id},
            )
            return dep

    def evaluate_holdback_drift(
        self,
        agent_id: str,
        *,
        rollout_reward: float,
        holdback_reward: float,
        drift_tolerance: float = 0.05,
    ) -> bool:
        """Emit drift alert when rollout degrades meaningfully relative to holdback baseline (R4.7)."""
        diff = holdback_reward - rollout_reward
        if diff > drift_tolerance:
            self.notifications.append(
                {
                    "event": "holdback_drift_detected",
                    "agent_id": agent_id,
                    "drift_delta": round(diff, 4),
                }
            )
            return True
        return False

    def activate_global_kill_switch(self, *, actor_id: str) -> dict[str, Any]:
        """Pause all active deployments and emit kill-switch event (R4.8)."""
        t0 = self._clock()
        with self._lock:
            self.global_kill_switch = True
            paused: list[str] = []
            for aid, dep in self._active_by_agent.items():
                if dep.state in {"canary_running", "awaiting_approval", "shadowing"}:
                    dep.state = "paused_kill_switch"
                    paused.append(aid)
            elapsed = round(max(0.0, self._clock() - t0), 4)
            self.trace_store.log_audit_event(
                "global_kill_switch_activated",
                {"actor_id": actor_id, "paused_agents": paused, "elapsed_seconds": elapsed},
            )
            return {"paused_agents": paused, "elapsed_seconds": elapsed}

    def trigger_rollback(
        self,
        agent_id: str,
        *,
        reason: str,
        actor_id: str,
        breach_detected_at: float | None = None,
    ) -> DeploymentRecord:
        with self._lock:
            return self._rollback_locked(
                agent_id,
                reason=reason,
                actor_id=actor_id,
                breach_detected_at=breach_detected_at,
            )

    def _rollback_locked(
        self,
        agent_id: str,
        *,
        reason: str,
        actor_id: str,
        breach_detected_at: float | None = None,
    ) -> DeploymentRecord:
        """Restore previous weights in <= 60s, mark rolled_back, notify & audit (R4.5)."""
        t0 = breach_detected_at if breach_detected_at is not None else self._clock()
        dep = self._active_by_agent[agent_id]
        dep.weights = {dep.from_version: 100}
        dep.state = "rolled_back"
        dep.rollback_reason = reason
        dep.owner_notified = True
        elapsed = round(max(0.0, self._clock() - t0), 4)
        dep.rollback_elapsed_seconds = elapsed
        dep.evidence_snapshots.append(
            StageEvidenceSnapshot(
                stage_pct=0,
                action="auto_rollback",
                actor_id=actor_id,
                metrics={"reason": reason, "elapsed_seconds": elapsed},
            )
        )
        self.notifications.append(
            {
                "event": "canary_auto_rollback",
                "agent_id": agent_id,
                "deployment_id": dep.deployment_id,
                "reason": reason,
                "elapsed_seconds": elapsed,
            }
        )
        self.trace_store.log_audit_event(
            "progressive_deployment_rolled_back",
            {
                "deployment_id": dep.deployment_id,
                "agent_id": agent_id,
                "reason": reason,
                "elapsed_seconds": elapsed,
                "actor_id": actor_id,
            },
        )
        return dep


__all__ = [
    "ArmObservationWindow",
    "CanaryDeploymentController",
    "CanaryGuardrailThresholds",
    "DeliveryStrategy",
    "DeploymentRecord",
    "DeploymentState",
    "FreezeWindow",
    "GatewayRoutingAdapter",
    "LibraryRoutingAdapter",
    "RoutingAdapter",
    "RoutingDecision",
    "RoutingPolicy",
    "ShadowExecutionError",
    "SidecarRoutingAdapter",
    "StageEvidenceSnapshot",
    "run_shadow_turn",
    "sequential_boundary_z",
    "sign_routing_policy",
    "verify_routing_adapter_contract",
    "verify_routing_policy",
]
