"""Statistical Gate v2 — Paired Task Bootstrap CI, A/A Noise Floor, & 3-Outcome Verdicts.

Implements Phase 3.5 Wave 2 Item 8:
- Unit of analysis is the task (paired per-task mean difference d_t = cand_t - base_t).
- Paired bootstrap 90% CI over tasks (lower bound must be > 0).
- Effective min gain = max(configured_gain, k * aa_noise_floor).
- Protected evaluator tamper detection (candidate protected digest must equal baseline digest).
- All-verifier relative regression check (every mode) + blocking absolute floor check.
- Activation rate comparison & composition shift flagging + common-verifier reward delta.
- Run validity: invalid-trial rate above limit -> inconclusive; below min_tasks ->
  inconclusive (insufficient_power, requiring recorded human override).
- Exit codes: 0 promote, 2 reject, 3 inconclusive.
"""

from __future__ import annotations

import random
import statistics
from typing import Any

from eval_framework.schemas import (
    AACalibrationRecord,
    AgentBundle,
    BenchmarkReport,
    CalibrationAnalyticsReport,
    PromotionDecision,
    PromotionVerdict,
    TaskVarianceStats,
    ValidityStatus,
    VerifierSpec,
)

EXIT_CODE_BY_VERDICT: dict[PromotionVerdict, int] = {
    "promote": 0,
    "reject": 2,
    "inconclusive": 3,
}


def paired_bootstrap_ci(
    deltas: list[float],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.90,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute non-parametric paired bootstrap CI and SE over per-task deltas.

    Returns (ci_lower, ci_upper, bootstrap_se).
    """
    n = len(deltas)
    if n == 0:
        return 0.0, 0.0, 0.0
    if n == 1:
        val = round(deltas[0], 6)
        return val, val, 0.0

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / float(n))

    means.sort()
    alpha = 1.0 - confidence
    lo_idx = max(0, round((alpha / 2.0) * (n_resamples - 1)))
    hi_idx = min(n_resamples - 1, round((1.0 - alpha / 2.0) * (n_resamples - 1)))
    se = statistics.pstdev(means)
    return round(means[lo_idx], 6), round(means[hi_idx], 6), round(se, 6)


def _valid_task_mean_reward(ts: TaskVarianceStats) -> float | None:
    valid_trials = [t for t in ts.trials if not t.invalidated]
    if not valid_trials:
        return None
    return statistics.mean(t.cumulative_reward for t in valid_trials)


def _compute_common_verifier_reward_delta(
    val_baseline: BenchmarkReport,
    val_candidate: BenchmarkReport,
    verifiers: list[VerifierSpec],
) -> float | None:
    """Compute mean reward delta restricted to verifiers active on BOTH arms per task."""
    weights = {v.verifier_id: v.weight for v in verifiers if v.enabled and v.weight > 0.0}
    base_by_task = {ts.task_id: ts for ts in val_baseline.task_stats}
    cand_by_task = {ts.task_id: ts for ts in val_candidate.task_stats}

    task_deltas: list[float] = []
    for tid in sorted(set(base_by_task.keys()) & set(cand_by_task.keys())):
        b_trials = [t for t in base_by_task[tid].trials if not t.invalidated]
        c_trials = [t for t in cand_by_task[tid].trials if not t.invalidated]
        if not b_trials or not c_trials:
            continue

        b_vids = set().union(*(t.verifier_scores.keys() for t in b_trials))
        c_vids = set().union(*(t.verifier_scores.keys() for t in c_trials))
        common_vids = [vid for vid in (b_vids & c_vids) if vid in weights]
        if not common_vids:
            continue

        def _arm_common_mean(trials, vids) -> float:
            per_trial = []
            for t in trials:
                present = [v for v in vids if v in t.verifier_scores]
                w_sum = sum(weights[v] for v in present)
                if w_sum > 0:
                    per_trial.append(sum(weights[v] * t.verifier_scores[v] for v in present) / w_sum)
            return statistics.mean(per_trial) if per_trial else 0.0

        task_deltas.append(_arm_common_mean(c_trials, common_vids) - _arm_common_mean(b_trials, common_vids))

    if not task_deltas:
        return None
    return round(statistics.mean(task_deltas), 6)


def build_aa_calibration_record(
    *,
    baseline_bundle: AgentBundle,
    arm_a: BenchmarkReport,
    arm_b: BenchmarkReport,
    bootstrap_seed: int = 42,
) -> AACalibrationRecord:
    """Measure the A/A noise floor comparing baseline against itself."""
    a_map = {ts.task_id: _valid_task_mean_reward(ts) for ts in arm_a.task_stats}
    b_map = {ts.task_id: _valid_task_mean_reward(ts) for ts in arm_b.task_stats}
    deltas = [
        b_map[tid] - a_map[tid]
        for tid in sorted(set(a_map.keys()) & set(b_map.keys()))
        if a_map[tid] is not None and b_map[tid] is not None
    ]
    mean_delta = round(statistics.mean(deltas), 6) if deltas else 0.0
    _, _, boot_se = paired_bootstrap_ci(deltas, seed=bootstrap_seed)
    # Conservative noise floor: max of observed |delta_AA| and paired bootstrap SE
    noise_floor = round(max(abs(mean_delta), boot_se), 6)

    digest = baseline_bundle.protected_digest
    judge_model = baseline_bundle.manifest.model_routing.cross_model_judge_model
    agent_id = baseline_bundle.manifest.agent_id
    return AACalibrationRecord(
        calibration_key=f"{agent_id}:{digest}:{judge_model}",
        agent_id=agent_id,
        evaluator_digest=digest,
        judge_model=judge_model,
        tasks_evaluated=len(deltas),
        trials_per_task=arm_a.trials_per_task,
        mean_delta_aa=mean_delta,
        bootstrap_se_aa=boot_se,
        noise_floor=noise_floor,
    )


def evaluate_statistical_gate_v2(
    baseline_bundle: AgentBundle,
    candidate_bundle: AgentBundle,
    val_baseline: BenchmarkReport,
    val_candidate: BenchmarkReport,
    *,
    aa_calibration: AACalibrationRecord | None = None,
    calibration_report: CalibrationAnalyticsReport | None = None,
    bootstrap_seed: int = 42,
    telemetry_manager: Any | None = None,
    trace_store: Any | None = None,
) -> PromotionDecision:
    """Evaluate Statistical Gate v2 and return a three-outcome PromotionDecision."""
    gate_policy = baseline_bundle.protected_policy.gate_policy
    protected_verifiers = baseline_bundle.protected_policy.verifiers or baseline_bundle.verifiers

    base_digest = baseline_bundle.protected_digest
    cand_digest = candidate_bundle.protected_digest
    reasons: list[str] = []

    # 1. Protected policy / evaluator tamper detection (Design Correction 2)
    tampering_detected = base_digest != cand_digest
    if tampering_detected:
        reasons.append(
            f"TAMPERING_DETECTED (REJECT): candidate protected policy/evaluator digest "
            f"({cand_digest[:12]}) differs from baseline ({base_digest[:12]})."
        )

    # 2. Run validity check (invalid trial / verifier error rate)
    total_trials = sum(len(ts.trials) for ts in val_baseline.task_stats) + sum(
        len(ts.trials) for ts in val_candidate.task_stats
    )
    total_invalid = val_baseline.invalidated_trials + val_candidate.invalidated_trials
    invalid_trial_rate = (total_invalid / float(total_trials)) if total_trials > 0 else 0.0

    validity_status: ValidityStatus = "valid"
    if tampering_detected:
        validity_status = "tampering_detected"
    elif invalid_trial_rate > gate_policy.max_invalid_trial_rate:
        validity_status = "invalid_error_rate"
        reasons.append(
            f"Run invalid (INCONCLUSIVE): invalid trial rate {invalid_trial_rate:.1%} "
            f"exceeds limit {gate_policy.max_invalid_trial_rate:.1%}."
        )

    # 3. Unit of analysis = task: compute paired per-task mean differences
    base_task_means = {ts.task_id: _valid_task_mean_reward(ts) for ts in val_baseline.task_stats}
    cand_task_means = {ts.task_id: _valid_task_mean_reward(ts) for ts in val_candidate.task_stats}
    paired_task_ids = [
        tid
        for tid in sorted(set(base_task_means.keys()) & set(cand_task_means.keys()))
        if base_task_means[tid] is not None and cand_task_means[tid] is not None
    ]
    paired_deltas = [cand_task_means[tid] - base_task_means[tid] for tid in paired_task_ids]
    paired_task_count = len(paired_deltas)

    # Fallback delta if synthetic BenchmarkReport has no task_stats (e.g., unit test fixtures)
    if paired_deltas:
        mean_delta = round(statistics.mean(paired_deltas), 6)
        ci_lower_90, ci_upper_90, bootstrap_se = paired_bootstrap_ci(
            paired_deltas,
            n_resamples=gate_policy.bootstrap_resamples,
            confidence=gate_policy.bootstrap_confidence,
            seed=bootstrap_seed,
        )
    else:
        mean_delta = round(val_candidate.mean_reward - val_baseline.mean_reward, 6)
        ci_lower_90 = mean_delta
        ci_upper_90 = mean_delta
        bootstrap_se = 0.0

    # 4. Statistical power check
    has_task_level_data = bool(val_baseline.task_stats and val_candidate.task_stats)
    power_status = (
        "insufficient_power"
        if (has_task_level_data and paired_task_count < gate_policy.min_tasks)
        else "adequate"
    )
    requires_human_override = power_status == "insufficient_power"
    if requires_human_override:
        reasons.append(
            f"Insufficient statistical power (INCONCLUSIVE): {paired_task_count} paired task(s) "
            f"< minimum required {gate_policy.min_tasks}; requires human override with recorded reason."
        )

    # 5. A/A noise floor & effective minimum gain
    aa_noise_floor = aa_calibration.noise_floor if aa_calibration is not None else 0.0
    effective_min_gain = round(
        max(gate_policy.min_reward_gain, gate_policy.aa_noise_multiplier_k * aa_noise_floor),
        6,
    )
    gain_ok = mean_delta >= effective_min_gain
    ci_ok = ci_lower_90 > 0.0
    reasons.append(
        f"Mean paired delta {mean_delta:+.4f} "
        f"({'PASS' if gain_ok else 'FAIL'}: requires >= +{effective_min_gain:.4f}, "
        f"configured=+{gate_policy.min_reward_gain:.2f}, AA_noise={aa_noise_floor:.4f})."
    )
    reasons.append(
        f"Paired bootstrap {int(gate_policy.bootstrap_confidence * 100)}% CI "
        f"[{ci_lower_90:+.4f}, {ci_upper_90:+.4f}] "
        f"({'PASS' if ci_ok else 'FAIL'}: lower bound must be > 0)."
    )

    # 6. Verifier checks using BASELINE protected verifiers ONLY:
    #    (a) absolute floor for blocking verifiers
    #    (b) relative regression tolerance for ALL verifiers of ANY mode
    blocking_regressions: list[str] = []
    relative_regressions: list[str] = []
    for spec in protected_verifiers:
        if not spec.enabled:
            continue
        vid = spec.verifier_id
        cand_score = val_candidate.per_verifier_mean.get(vid)
        base_score = val_baseline.per_verifier_mean.get(vid)

        if (
            spec.mode in ("pre_action", "pre_delivery")
            and cand_score is not None
            and cand_score < spec.threshold
        ):
            blocking_regressions.append(
                f"{vid} ({cand_score:.4f} < floor {spec.threshold:.2f})"
            )

        if cand_score is not None and base_score is not None:
            v_delta = cand_score - base_score
            if v_delta < -gate_policy.max_verifier_regression_tol:
                relative_regressions.append(
                    f"{vid} ({base_score:.4f} -> {cand_score:.4f}, delta {v_delta:+.4f} "
                    f"< -{gate_policy.max_verifier_regression_tol:.2f})"
                )

    blocking_ok = not blocking_regressions
    relative_ok = not relative_regressions
    if blocking_ok:
        reasons.append("All blocking verifiers above floor threshold (PASS).")
    else:
        reasons.append(
            f"Blocking verifier floor regressions (FAIL): {', '.join(blocking_regressions)}."
        )
    if relative_ok:
        reasons.append(
            f"No verifier regressed beyond -{gate_policy.max_verifier_regression_tol:.2f} "
            "relative to baseline (PASS)."
        )
    else:
        reasons.append(
            f"Relative verifier regressions (FAIL): {', '.join(relative_regressions)}."
        )

    # 7. Compare like with like: activation rates & composition shift
    act_base = dict(val_baseline.verifier_activation_rates)
    act_cand = dict(val_candidate.verifier_activation_rates)
    composition_shift_verifiers: list[str] = []
    for vid in sorted(set(act_base.keys()) | set(act_cand.keys())):
        b_rate = act_base.get(vid, 0.0)
        c_rate = act_cand.get(vid, 0.0)
        if abs(c_rate - b_rate) > gate_policy.max_activation_shift:
            composition_shift_verifiers.append(f"{vid} ({b_rate:.0%} -> {c_rate:.0%})")
    if composition_shift_verifiers:
        reasons.append(
            f"Composition shift flagged: {', '.join(composition_shift_verifiers)}."
        )
    common_delta = _compute_common_verifier_reward_delta(
        val_baseline, val_candidate, protected_verifiers
    )

    # 8. Latency & cost SLA bounds
    latency_change_pct = (
        (val_candidate.mean_latency_ms - val_baseline.mean_latency_ms) / val_baseline.mean_latency_ms
        if val_baseline.mean_latency_ms > 0
        else 0.0
    )
    if val_baseline.mean_cost_usd > 0:
        cost_change_pct = (
            val_candidate.mean_cost_usd - val_baseline.mean_cost_usd
        ) / val_baseline.mean_cost_usd
    elif val_baseline.mean_tokens > 0:
        cost_change_pct = (
            val_candidate.mean_tokens - val_baseline.mean_tokens
        ) / val_baseline.mean_tokens
    else:
        cost_change_pct = 0.0

    latency_ok = latency_change_pct <= gate_policy.max_latency_increase_pct
    cost_ok = cost_change_pct <= gate_policy.max_cost_increase_pct
    reasons.append(
        f"Latency change {latency_change_pct:+.1%} "
        f"({'PASS' if latency_ok else 'FAIL'}: limit <= +{gate_policy.max_latency_increase_pct:.0%})."
    )
    reasons.append(
        f"Cost/token change {cost_change_pct:+.1%} "
        f"({'PASS' if cost_ok else 'FAIL'}: limit <= +{gate_policy.max_cost_increase_pct:.0%})."
    )

    # 8b. Wave D2: Calibration feeds the gate — drifting or under-labeled LLM judges
    #     are flagged `judge_unverified` and CANNOT promote silently (requires human override).
    judge_unverified_verifiers: list[str] = []
    if calibration_report is not None:
        llm_specs = [
            s
            for s in protected_verifiers
            if s.enabled and s.kind in ("fast_llm", "cross_model_llm")
        ]
        for spec in llm_specs:
            vid = spec.verifier_id
            m = calibration_report.uniform_stream.get(vid)
            if m is None:
                judge_unverified_verifiers.append(
                    f"{vid} (insufficient labels: 0 < {gate_policy.min_calibration_labels})"
                )
            elif m.n_labels < gate_policy.min_calibration_labels:
                judge_unverified_verifiers.append(
                    f"{vid} (insufficient labels: {m.n_labels} < {gate_policy.min_calibration_labels})"
                )
            elif (
                m.mae_ci_upper is not None
                and m.mae_ci_upper > gate_policy.max_judge_mae_tolerance
            ):
                judge_unverified_verifiers.append(
                    f"{vid} (MAE CI upper {m.mae_ci_upper:.4f} > tolerance {gate_policy.max_judge_mae_tolerance:.2f})"
                )

    judge_unverified = bool(judge_unverified_verifiers)
    if judge_unverified:
        requires_human_override = True
        if validity_status == "valid":
            validity_status = "judge_unverified"
        reasons.append(
            f"Judge calibration unverified (needs_override — requires recorded human override): "
            f"{', '.join(judge_unverified_verifiers)}."
        )
        if telemetry_manager is not None and hasattr(telemetry_manager, "record_judge_unverified"):
            for entry in judge_unverified_verifiers:
                telemetry_manager.record_judge_unverified(
                    agent_version=candidate_bundle.manifest.version,
                    verifier_id=entry.split(" ", 1)[0],
                    reason=entry,
                )
        if trace_store is not None and hasattr(trace_store, "log_audit_event"):
            trace_store.log_audit_event(
                "judge_unverified_flagged",
                {
                    "actor_id": "statistical_gate_v2",
                    "candidate_version": candidate_bundle.manifest.version,
                    "verifiers": list(judge_unverified_verifiers),
                },
            )

    # 9. Final Three-Outcome Verdict: promote | reject | inconclusive
    needs_override = bool(requires_human_override or judge_unverified)
    if tampering_detected:
        verdict: PromotionVerdict = "reject"
    elif validity_status != "valid" or power_status == "insufficient_power" or judge_unverified:
        verdict = "inconclusive"
    elif gain_ok and ci_ok and blocking_ok and relative_ok and latency_ok and cost_ok:
        verdict = "promote"
    else:
        verdict = "reject"

    return PromotionDecision(
        verdict=verdict,
        promoted=(verdict == "promote"),
        baseline_version=baseline_bundle.manifest.version,
        candidate_version=candidate_bundle.manifest.version,
        baseline_val_reward=val_baseline.mean_reward,
        candidate_val_reward=val_candidate.mean_reward,
        reward_delta=mean_delta,
        min_required_gain=gate_policy.min_reward_gain,
        effective_min_gain=effective_min_gain,
        aa_noise_floor=aa_noise_floor,
        ci_lower_90=ci_lower_90,
        ci_upper_90=ci_upper_90,
        bootstrap_se=bootstrap_se,
        paired_task_count=paired_task_count,
        min_tasks_required=gate_policy.min_tasks,
        invalid_trial_rate=round(invalid_trial_rate, 4),
        validity_status=validity_status,
        power_status=power_status,
        requires_human_override=requires_human_override,
        needs_override=needs_override,
        tampering_detected=tampering_detected,
        judge_unverified=judge_unverified,
        judge_unverified_verifiers=judge_unverified_verifiers,
        baseline_evaluator_digest=base_digest,
        candidate_evaluator_digest=cand_digest,
        blocking_regressions=blocking_regressions,
        relative_verifier_regressions=relative_regressions,
        activation_rates_baseline=act_base,
        activation_rates_candidate=act_cand,
        composition_shift_verifiers=composition_shift_verifiers,
        common_verifier_reward_delta=common_delta,
        latency_change_pct=round(latency_change_pct, 4),
        cost_change_pct=round(cost_change_pct, 4),
        reasons=reasons,
    )
