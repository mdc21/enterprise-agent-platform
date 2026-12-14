"""Calibration Workbench Analytics, Blind Redaction, Weighted Kappa & Dual-Stream Sampling.

Implements Phase 4 Wave D — Items D1 & D2:
- **Blind scoring**: `serialize_for_blind_review()` strips AI judge scores, pass flags, and
  judge explanations from pending calibration items until a human submits a review.
- **Dual sampling streams**: Capped uniform random stream (for unbiased MAE) + stratified
  stream (near-threshold and verifier-disagreement cases), tracked & reported separately.
- **Per-verifier MAE with bootstrap 90% CIs & chronological trend**.
- **Quadratic weighted Cohen's kappa** over double-scored ternary `{0.0, 0.5, 1.0}` items.
- **D2 Gate signal (`judge_unverified`)**: Flags any verifier whose uniform MAE CI upper
  bound exceeds `mae_tolerance` OR which has fewer than `min_labels` human labels.
"""

from __future__ import annotations

import random
from typing import Any, Literal

from eval_framework.schemas import (
    CalibrationAnalyticsReport,
    CalibrationAuditItem,
    EvaluationRecord,
    MAETrendPoint,
    VerifierCalibrationMetrics,
)

TERNARY_LEVELS: tuple[float, ...] = (0.0, 0.5, 1.0)
_LEVEL_INDEX: dict[float, int] = {0.0: 0, 0.5: 1, 1.0: 2}


def should_sample_stratified(
    record: EvaluationRecord,
    *,
    near_threshold_margin: float = 0.10,
    disagreement_spread: float = 0.40,
) -> tuple[bool, str]:
    """Identify high-leverage near-threshold or verifier-disagreement evaluations."""
    active = [r for r in record.results if not r.skipped]
    if not active:
        return False, ""

    for r in active:
        if abs(float(r.score) - float(r.threshold)) <= near_threshold_margin:
            return True, f"near_threshold:{r.verifier_id}"

    if len(active) >= 2:
        scores = [float(r.score) for r in active]
        spread = max(scores) - min(scores)
        if spread >= disagreement_spread:
            return True, f"verifier_disagreement:spread={spread:.2f}"

    return False, ""


def compute_mae_with_ci(
    abs_errors: list[float],
    *,
    confidence: float = 0.90,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute Mean Absolute Error and non-parametric bootstrap confidence interval."""
    n = len(abs_errors)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean_val = sum(abs_errors) / float(n)
    if n == 1:
        r = round(mean_val, 4)
        return r, r, r

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        sample = [abs_errors[rng.randrange(n)] for _ in range(n)]
        boot_means.append(sum(sample) / float(n))
    boot_means.sort()
    alpha = 1.0 - confidence
    lo_idx = max(0, round((alpha / 2.0) * (n_resamples - 1)))
    hi_idx = min(n_resamples - 1, round((1.0 - alpha / 2.0) * (n_resamples - 1)))
    return round(mean_val, 4), round(boot_means[lo_idx], 4), round(boot_means[hi_idx], 4)


def compute_quadratic_weighted_kappa(pairs: list[tuple[float, float]]) -> float | None:
    """Compute quadratic weighted Cohen's kappa over ternary `{0.0, 0.5, 1.0}` double-scored pairs."""
    if not pairs:
        return None
    k = len(TERNARY_LEVELS)
    obs = [[0.0] * k for _ in range(k)]
    row_totals = [0.0] * k
    col_totals = [0.0] * k

    for r1, r2 in pairs:
        i = _LEVEL_INDEX.get(round(float(r1), 1))
        j = _LEVEL_INDEX.get(round(float(r2), 1))
        if i is None or j is None:
            continue
        obs[i][j] += 1.0
        row_totals[i] += 1.0
        col_totals[j] += 1.0

    total = sum(row_totals)
    if total == 0:
        return None

    denom_sq = float((k - 1) ** 2)
    weighted_obs = 0.0
    weighted_exp = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / denom_sq
            o_ij = obs[i][j] / total
            e_ij = (row_totals[i] / total) * (col_totals[j] / total)
            weighted_obs += w * o_ij
            weighted_exp += w * e_ij

    if weighted_exp == 0.0:
        return 1.0 if weighted_obs == 0.0 else 0.0
    return round(1.0 - (weighted_obs / weighted_exp), 4)


def serialize_for_blind_review(
    item: CalibrationAuditItem,
    *,
    viewer_id: str | None = None,
    reveal_for_reviewed: bool = True,
) -> dict[str, Any]:
    """Serialize a CalibrationAuditItem with AI judge scores HIDDEN until review is submitted.

    - If `item.status == "pending"`, AI scores/explanations are stripped completely.
    - If `viewer_id` is provided and has not yet scored a double-scoring item, blind mode
      remains enforced for that viewer until they submit their own review.
    """
    viewer_has_reviewed = bool(
        viewer_id and any(rev.reviewer_id == viewer_id for rev in item.reviews)
    )
    can_reveal = (
        reveal_for_reviewed
        and item.status == "reviewed"
        and (viewer_id is None or viewer_has_reviewed or len(item.reviews) >= 2)
    )

    payload = item.model_dump(mode="json")
    payload["blind_mode"] = not can_reveal
    payload["double_scored"] = len(item.reviews) >= 2

    if not can_reveal:
        payload["verifier_results"] = [
            {
                "verifier_id": r.verifier_id,
                "mode": r.mode,
                "skipped": r.skipped,
                # AI judge score, pass flag & explanation strictly withheld during blind scoring
                "score": None,
                "passed": None,
                "explanation": "[HIDDEN UNTIL HUMAN REVIEW SUBMITTED]",
            }
            for r in item.verifier_results
        ]
        # Also hide other reviewers' raw scores until this viewer submits
        payload["reviews"] = [
            {"review_id": rev.review_id, "reviewer_id": rev.reviewer_id, "reviewed_at": rev.reviewed_at}
            for rev in item.reviews
        ]
        payload["human_scores"] = None
    return payload


def _build_stream_metrics(
    items: list[CalibrationAuditItem],
    *,
    stream: Literal["uniform", "stratified", "overall"],
    mae_tolerance: float,
    min_labels: int,
    bootstrap_seed: int = 42,
) -> dict[str, VerifierCalibrationMetrics]:
    """Aggregate per-verifier MAE, 90% CI, trend, weighted kappa, and judge_unverified flag."""
    # Sort chronologically for trend calculation
    sorted_items = sorted(items, key=lambda it: it.sampled_at)

    errors_by_vid: dict[str, list[tuple[str, float]]] = {}
    exact_by_vid: dict[str, list[int]] = {}
    double_pairs_by_vid: dict[str, list[tuple[float, float]]] = {}

    for item in sorted_items:
        if item.status != "reviewed" or not item.human_scores:
            continue
        ai_map = {r.verifier_id: float(r.score) for r in item.verifier_results if not r.skipped}
        bucket = item.sampled_at[:10] if len(item.sampled_at) >= 10 else item.sampled_at

        for vid, human_score in item.human_scores.items():
            if vid not in ai_map:
                continue
            err = abs(float(human_score) - ai_map[vid])
            errors_by_vid.setdefault(vid, []).append((bucket, err))
            exact_by_vid.setdefault(vid, []).append(1 if err <= 0.10 else 0)

        # Double-scoring pairs for quadratic weighted kappa
        if len(item.reviews) >= 2:
            r1 = item.reviews[0].human_scores
            r2 = item.reviews[1].human_scores
            for vid in sorted(set(r1.keys()) & set(r2.keys())):
                double_pairs_by_vid.setdefault(vid, []).append((float(r1[vid]), float(r2[vid])))

    all_vids = sorted(set(errors_by_vid.keys()) | set(double_pairs_by_vid.keys()))
    out: dict[str, VerifierCalibrationMetrics] = {}

    for vid in all_vids:
        err_entries = errors_by_vid.get(vid, [])
        errs = [e for _, e in err_entries]
        n_labels = len(errs)
        mae, ci_lo, ci_hi = compute_mae_with_ci(errs, seed=bootstrap_seed) if errs else (None, None, None)
        exact_hits = exact_by_vid.get(vid, [])
        exact_rate = round(sum(exact_hits) / float(len(exact_hits)), 4) if exact_hits else None

        # Group chronological trend by date bucket (YYYY-MM-DD)
        by_bucket: dict[str, list[float]] = {}
        for b, e in err_entries:
            by_bucket.setdefault(b, []).append(e)
        trend = [
            MAETrendPoint(bucket=b, mae=round(sum(vals) / float(len(vals)), 4), n_labels=len(vals))
            for b, vals in sorted(by_bucket.items())
        ]

        pairs = double_pairs_by_vid.get(vid, [])
        kappa = compute_quadratic_weighted_kappa(pairs)

        unverified = False
        reason = ""
        mae_display = f"{mae:.4f}" if mae is not None else "insufficient labels"
        if n_labels < min_labels:
            unverified = True
            mae_display = "insufficient labels"
            reason = f"insufficient labels ({n_labels} < {min_labels})"
        elif ci_hi is not None and ci_hi > mae_tolerance:
            unverified = True
            reason = f"mae_ci_upper_exceeds_tolerance ({ci_hi:.4f} > {mae_tolerance:.2f})"

        out[vid] = VerifierCalibrationMetrics(
            verifier_id=vid,
            stream=stream,
            n_labels=n_labels,
            mae=mae,
            mae_display=mae_display,
            mae_ci_lower=ci_lo,
            mae_ci_upper=ci_hi,
            exact_match_rate=exact_rate,
            n_double_scored=len(pairs),
            weighted_kappa=kappa,
            trend=trend,
            judge_unverified=unverified,
            unverified_reason=reason,
        )

    return out


def compute_calibration_analytics(
    items: list[CalibrationAuditItem],
    *,
    mae_tolerance: float = 0.20,
    min_labels: int = 10,
    bootstrap_seed: int = 42,
) -> CalibrationAnalyticsReport:
    """Compute dual-stream calibration metrics (uniform vs. stratified reported separately)."""
    uniform_items = [it for it in items if it.sampling_stream == "uniform"]
    stratified_items = [it for it in items if it.sampling_stream == "stratified"]

    uniform_metrics = _build_stream_metrics(
        uniform_items,
        stream="uniform",
        mae_tolerance=mae_tolerance,
        min_labels=min_labels,
        bootstrap_seed=bootstrap_seed,
    )
    stratified_metrics = _build_stream_metrics(
        stratified_items,
        stream="stratified",
        mae_tolerance=mae_tolerance,
        min_labels=min_labels,
        bootstrap_seed=bootstrap_seed,
    )
    overall_metrics = _build_stream_metrics(
        items,
        stream="overall",
        mae_tolerance=mae_tolerance,
        min_labels=min_labels,
        bootstrap_seed=bootstrap_seed,
    )

    # Judge verification uses the UNBIASED uniform stream (D1/D2)
    unverified_vids = sorted(
        vid for vid, m in uniform_metrics.items() if m.judge_unverified
    )

    return CalibrationAnalyticsReport(
        mae_tolerance=mae_tolerance,
        min_labels=min_labels,
        total_items=len(items),
        pending_items=sum(1 for it in items if it.status == "pending"),
        reviewed_items=sum(1 for it in items if it.status == "reviewed"),
        uniform_items=len(uniform_items),
        stratified_items=len(stratified_items),
        double_scored_items=sum(1 for it in items if len(it.reviews) >= 2),
        uniform_stream=uniform_metrics,
        stratified_stream=stratified_metrics,
        overall=overall_metrics,
        unverified_verifiers=unverified_vids,
    )
