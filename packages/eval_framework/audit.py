"""Git-backed auditability and Markdown diff/justification generator (Tech Spec Sec 3.D)."""

from __future__ import annotations

import difflib
import logging
import subprocess
from pathlib import Path

from eval_framework.schemas import FixerRunReport

logger = logging.getLogger(__name__)


def _collect_relative_files(root: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    if not root.exists():
        return files
    for path in sorted(root.rglob("*")):
        if (
            path.is_file()
            and path.name != "audit_report.md"
            and not path.name.startswith("checkpoint_")
        ):
            rel = path.relative_to(root).as_posix()
            files[rel] = path.read_text(encoding="utf-8")
    return files


def generate_bundle_unified_diff(
    baseline_dir: Path,
    candidate_dir: Path,
    *,
    baseline_label: str,
    candidate_label: str,
) -> str:
    """Produce a deterministic human-readable unified diff between vN and vN+1 bundles."""
    base_files = _collect_relative_files(baseline_dir)
    cand_files = _collect_relative_files(candidate_dir)
    all_keys = sorted(set(base_files.keys()) | set(cand_files.keys()))

    chunks: list[str] = []
    for rel in all_keys:
        old_lines = base_files.get(rel, "").splitlines(keepends=True)
        new_lines = cand_files.get(rel, "").splitlines(keepends=True)
        if old_lines == new_lines:
            continue
        diff = difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{baseline_label}/{rel}",
            tofile=f"b/{candidate_label}/{rel}",
        )
        chunks.append("".join(diff))

    return "\n".join(chunks).strip()


def try_create_git_branch(repo_root: Path, branch_name: str) -> str | None:
    """Create and switch to a new Git branch if inside a Git repo with a valid HEAD."""
    try:
        check = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if check.returncode != 0:
            logger.info("Git HEAD not initialized; skipping branch creation for %s.", branch_name)
            return None

        res = subprocess.run(
            ["git", "checkout", "-b", branch_name],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            return branch_name
        logger.warning("Could not create git branch %s: %s", branch_name, res.stderr.strip())
        return None
    except OSError as exc:
        logger.warning("Git unavailable (%s); continuing with unified diff audit only.", exc)
        return None


def render_audit_report_markdown(report: FixerRunReport) -> str:
    """Render a complete, traceable Markdown audit report linking every edit to failing traces."""
    p = report.promotion
    status_badge = p.verdict.upper()

    lines: list[str] = [
        f"# Fixer Optimization Audit Report: `{report.baseline_version}` → `{report.candidate_version}`",
        "",
        f"- **Run ID:** `{report.run_id}`",
        f"- **Timestamp (UTC):** `{report.timestamp}`",
        f"- **Promotion Verdict:** **{status_badge}** (promoted version: `{report.promoted_version or 'none'}`, human review required: `{p.requires_human_review}`)",
        f"- **Validity / Power:** `{p.validity_status}` / `{p.power_status}` (`{p.paired_task_count}` paired tasks, min `{p.min_tasks_required}`, invalid trial rate `{p.invalid_trial_rate:.1%}`)",
        f"- **Baseline Bundle Digest:** `{report.baseline_bundle_digest or report.val_baseline.bundle_digest}`",
        f"- **Candidate Bundle Digest:** `{report.candidate_bundle_digest or report.val_candidate.bundle_digest}`",
        f"- **Protected Evaluator Digest:** `{p.baseline_evaluator_digest or report.evaluator_digest}` (tampering: `{p.tampering_detected}`)",
        f"- **Judge Models / Prompt Hash:** `{', '.join(report.judge_models) or 'n/a'}` / `{report.judge_prompt_hash or 'n/a'}`",
        f"- **Dataset Hashes (train / val):** `{report.train_dataset_hash[:16] if report.train_dataset_hash else 'n/a'}` / `{report.val_dataset_hash[:16] if report.val_dataset_hash else 'n/a'}`",
        f"- **Git SHA / Branch:** `{report.git_sha or 'unknown'}` / `{report.git_branch or 'n/a (local diff only)'}`",
        f"- **Candidate Directory:** `{report.candidate_dir or 'n/a'}`",
        f"- **Interleaving Seed:** `{report.interleaving_seed}`",
        "",
        "## 1. Statistical Gate v2 Verdict",
        "",
        "| Metric | Baseline (`"
        + report.baseline_version
        + "`) | Candidate (`"
        + report.candidate_version
        + "`) | Delta / Statistical Check |",
        "|---|---:|---:|---|",
        (
            f"| Validation Mean Reward | {p.baseline_val_reward:.4f} | {p.candidate_val_reward:.4f} "
            f"| `{p.reward_delta:+.4f}` (effective min `+{p.effective_min_gain:.4f}`, A/A noise `{p.aa_noise_floor:.4f}`) |"
        ),
        (
            f"| Paired Bootstrap 90% CI | — | — "
            f"| `[{p.ci_lower_90:+.4f}, {p.ci_upper_90:+.4f}]` (SE `{p.bootstrap_se:.4f}`, lower must be `> 0`) |"
        ),
        (
            f"| Validation Worst-Case (Min) | {report.val_baseline.min_reward:.4f} "
            f"| {report.val_candidate.min_reward:.4f} | variance: `{report.val_candidate.mean_variance:.5f}` |"
        ),
        (
            f"| Mean Latency (ms) | {report.val_baseline.mean_latency_ms:.1f} "
            f"| {report.val_candidate.mean_latency_ms:.1f} | `{p.latency_change_pct:+.1%}` |"
        ),
        (
            f"| Mean Cost (USD) | ${report.val_baseline.mean_cost_usd:.6f} "
            f"| ${report.val_candidate.mean_cost_usd:.6f} | `{p.cost_change_pct:+.1%}` |"
        ),
        "",
    ]

    if p.blocking_regressions:
        lines.append(f"**Blocking Floor Regressions:** {', '.join(p.blocking_regressions)}")
        lines.append("")
    if p.relative_verifier_regressions:
        lines.append(f"**Relative Verifier Regressions:** {', '.join(p.relative_verifier_regressions)}")
        lines.append("")
    if p.composition_shift_verifiers:
        lines.append(
            f"**Activation Composition Shift:** {', '.join(p.composition_shift_verifiers)} "
            f"(common-verifier reward delta: `{p.common_verifier_reward_delta}`)"
        )
        lines.append("")
    if p.reasons:
        lines.append("**Gate Evaluation Notes:**")
        for reason in p.reasons:
            lines.append(f"- {reason}")
        lines.append("")

    lines.extend(["## 2. Train Failure Clusters (Root Cause Evidence)", ""])
    if not report.failure_clusters:
        lines.append("No failure clusters identified.")
    else:
        for idx, cluster in enumerate(report.failure_clusters, start=1):
            trace_links = ", ".join(f"`{tid}`" for tid in cluster.affected_trace_ids)
            task_links = ", ".join(f"`{tid}`" for tid in cluster.affected_task_ids)
            lines.extend(
                [
                    f"### Cluster {idx}: `{cluster.failure_mode}` (verifier `{cluster.verifier_id}`)",
                    f"- **Mean Score:** `{cluster.mean_score:.4f}`",
                    f"- **Affected Tasks:** {task_links}",
                    f"- **Failing Trace IDs:** {trace_links}",
                    "- **Sample Verifier Explanations:**",
                ]
            )
            for exp in cluster.sample_explanations[:5]:
                lines.append(f"  - {exp}")
            lines.append("")

    lines.extend(["## 3. Applied Patches & Trace Justification", ""])
    if not report.patches_applied:
        lines.append("No patches were applied.")
    else:
        for idx, patch in enumerate(report.patches_applied, start=1):
            traces = ", ".join(f"`{tid}`" for tid in patch.target_trace_ids) or "none"
            lines.extend(
                [
                    f"### Patch {idx}: `{patch.tool_name}`",
                    f"- **Summary:** {patch.summary}",
                    f"- **Rationale:** {patch.rationale}",
                    f"- **Linked Failing Trace IDs:** {traces}",
                    f"- **Validated Arguments:** `{patch.arguments}`",
                    "",
                ]
            )

    lines.extend(
        [
            "## 4. Per-Verifier Validation Breakdown & Activation Rates",
            "",
            "| Verifier | Baseline Mean | Candidate Mean | Candidate Min | Base Activation | Cand Activation |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    all_vids = sorted(
        set(report.val_baseline.per_verifier_mean.keys())
        | set(report.val_candidate.per_verifier_mean.keys())
        | set(p.activation_rates_baseline.keys())
        | set(p.activation_rates_candidate.keys())
    )
    for vid in all_vids:
        b_mean = report.val_baseline.per_verifier_mean.get(vid, 0.0)
        c_mean = report.val_candidate.per_verifier_mean.get(vid, 0.0)
        c_min = report.val_candidate.per_verifier_min.get(vid, 0.0)
        b_act = p.activation_rates_baseline.get(vid, 0.0)
        c_act = p.activation_rates_candidate.get(vid, 0.0)
        lines.append(
            f"| `{vid}` | {b_mean:.4f} | {c_mean:.4f} | {c_min:.4f} | {b_act:.0%} | {c_act:.0%} |"
        )

    lines.extend(["", "## 5. Bundle Diff (`vN` vs `vN+1`)", ""])
    if report.git_diff:
        lines.extend(["```diff", report.git_diff, "```"])
    else:
        lines.append("_No file differences detected._")

    return "\n".join(lines).rstrip() + "\n"


def write_audit_report(report: FixerRunReport, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_audit_report_markdown(report), encoding="utf-8")
    return output_path
