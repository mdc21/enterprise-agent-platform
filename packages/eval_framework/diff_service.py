"""Version & Candidate Side-by-Side Diff Service (Phase 4 Wave D — Item D3).

Builds structured, read-only-protected diff payloads for the Control Plane UI:
- Tunable files (`prompts/*`, `domain_config.yaml`, `few_shots.yaml`, tool descriptions in
  `manifest.yaml`): line-by-line side-by-side hunks (`same`, `added`, `removed`, `changed`).
- Protected files (`policy/verifiers.yaml`, `policy/tool_policy.yaml`, `policy/gate_policy.yaml`):
  shown strictly `read_only: true` with SHA-256 digest comparison (`unchanged: bool`).
- Evaluation provenance from `fixer_report.json`: per-task paired deltas with intervals,
  patch -> failing trace -> verifier explanation links, and the 3-outcome Statistical Gate v2 verdict.
"""

from __future__ import annotations

import difflib
import hashlib
import statistics
from pathlib import Path
from typing import Any

import yaml

from eval_framework.schemas import AgentBundle, FixerRunReport
from eval_framework.statistical_gate import paired_bootstrap_ci

PROTECTED_REL_PATHS: tuple[str, ...] = (
    "policy/verifiers.yaml",
    "policy/tool_policy.yaml",
    "policy/gate_policy.yaml",
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_side_by_side_rows(left_text: str, right_text: str) -> list[dict[str, Any]]:
    """Compute side-by-side line diff rows between baseline (left) and candidate (right)."""
    left_lines = left_text.splitlines()
    right_lines = right_text.splitlines()
    matcher = difflib.SequenceMatcher(None, left_lines, right_lines)
    rows: list[dict[str, Any]] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                rows.append(
                    {
                        "kind": "same",
                        "left_no": i1 + offset + 1,
                        "left": left_lines[i1 + offset],
                        "right_no": j1 + offset + 1,
                        "right": right_lines[j1 + offset],
                    }
                )
        elif tag == "replace":
            span = max(i2 - i1, j2 - j1)
            for offset in range(span):
                l_idx = i1 + offset
                r_idx = j1 + offset
                rows.append(
                    {
                        "kind": "changed",
                        "left_no": (l_idx + 1) if l_idx < i2 else None,
                        "left": left_lines[l_idx] if l_idx < i2 else "",
                        "right_no": (r_idx + 1) if r_idx < j2 else None,
                        "right": right_lines[r_idx] if r_idx < j2 else "",
                    }
                )
        elif tag == "delete":
            for l_idx in range(i1, i2):
                rows.append(
                    {
                        "kind": "removed",
                        "left_no": l_idx + 1,
                        "left": left_lines[l_idx],
                        "right_no": None,
                        "right": "",
                    }
                )
        elif tag == "insert":
            for r_idx in range(j1, j2):
                rows.append(
                    {
                        "kind": "added",
                        "left_no": None,
                        "left": "",
                        "right_no": r_idx + 1,
                        "right": right_lines[r_idx],
                    }
                )
    return rows


def _extract_tool_descriptions_yaml(bundle_dir: Path) -> str:
    manifest_path = bundle_dir / "manifest.yaml"
    if not manifest_path.exists():
        return ""
    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    tool_schemas = raw.get("tool_schemas", {})
    if not tool_schemas:
        return "# (no tool descriptions in manifest.yaml)"
    return yaml.safe_dump({"tool_schemas": tool_schemas}, sort_keys=True)


def list_candidates(agent_dir: Path | str) -> list[dict[str, Any]]:
    """List candidate runs under `<agent_dir>/candidates/` with gate verdict summaries."""
    cand_root = Path(agent_dir).resolve() / "candidates"
    if not cand_root.exists():
        return []
    out: list[dict[str, Any]] = []
    for child in sorted(cand_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not child.is_dir() or not (child / "manifest.yaml").exists():
            continue
        entry: dict[str, Any] = {
            "run_id": child.name,
            "candidate_dir": str(child),
            "has_report": (child / "fixer_report.json").exists(),
            "verdict": None,
            "baseline_version": None,
            "reward_delta": None,
            "requires_human_override": False,
            "judge_unverified": False,
            "tampering_detected": False,
            "promoted_version": None,
        }
        rep_path = child / "fixer_report.json"
        if rep_path.exists():
            rep = FixerRunReport.model_validate_json(rep_path.read_text(encoding="utf-8"))
            entry.update(
                {
                    "timestamp": rep.timestamp,
                    "baseline_version": rep.baseline_version,
                    "verdict": rep.promotion.verdict,
                    "reward_delta": rep.promotion.reward_delta,
                    "ci_90": [rep.promotion.ci_lower_90, rep.promotion.ci_upper_90],
                    "requires_human_override": rep.promotion.requires_human_override,
                    "requires_human_review": rep.promotion.requires_human_review,
                    "judge_unverified": rep.promotion.judge_unverified,
                    "tampering_detected": rep.promotion.tampering_detected,
                    "promoted_version": rep.promoted_version,
                    "patches_count": len(rep.patches_applied),
                }
            )
        out.append(entry)
    return out


def build_candidate_diff_report(
    agent_dir: Path | str,
    *,
    baseline_version: str,
    candidate_run_id: str,
) -> dict[str, Any]:
    """Build complete D3 side-by-side diff, read-only protected policy check & provenance payload."""
    root = Path(agent_dir).resolve()
    base_dir = (root / "versions" / baseline_version).resolve()
    cand_dir = (root / "candidates" / candidate_run_id).resolve()

    if cand_dir.parent != (root / "candidates").resolve():
        raise ValueError(f"Invalid candidate_run_id: {candidate_run_id!r}")
    if not (base_dir / "manifest.yaml").exists():
        raise FileNotFoundError(f"Baseline version '{baseline_version}' not found at {base_dir}")
    if not (cand_dir / "manifest.yaml").exists():
        raise FileNotFoundError(f"Candidate '{candidate_run_id}' not found at {cand_dir}")

    base_bundle = AgentBundle.from_dir(base_dir)
    cand_bundle = AgentBundle.from_dir(cand_dir)

    # 1. Tunable file diffs (prompts, domain_config, few_shots, tool descriptions)
    tunable_files: list[dict[str, Any]] = []

    prompt_names = sorted(
        {p.name for p in (base_dir / "prompts").glob("*.md")}
        | {p.name for p in (cand_dir / "prompts").glob("*.md")}
        if (base_dir / "prompts").exists() or (cand_dir / "prompts").exists()
        else set()
    )
    for pname in prompt_names:
        b_txt = (base_dir / "prompts" / pname).read_text(encoding="utf-8") if (base_dir / "prompts" / pname).exists() else ""
        c_txt = (cand_dir / "prompts" / pname).read_text(encoding="utf-8") if (cand_dir / "prompts" / pname).exists() else ""
        tunable_files.append(
            {
                "path": f"prompts/{pname}",
                "category": "prompt",
                "changed": b_txt != c_txt,
                "left_text": b_txt,
                "right_text": c_txt,
                "rows": compute_side_by_side_rows(b_txt, c_txt),
            }
        )

    for rel, cat in (("domain_config.yaml", "domain_config"), ("few_shots.yaml", "few_shots")):
        b_p = base_dir / rel
        c_p = cand_dir / rel
        if b_p.exists() or c_p.exists():
            b_txt = b_p.read_text(encoding="utf-8") if b_p.exists() else ""
            c_txt = c_p.read_text(encoding="utf-8") if c_p.exists() else ""
            tunable_files.append(
                {
                    "path": rel,
                    "category": cat,
                    "changed": b_txt != c_txt,
                    "left_text": b_txt,
                    "right_text": c_txt,
                    "rows": compute_side_by_side_rows(b_txt, c_txt),
                }
            )

    b_tools = _extract_tool_descriptions_yaml(base_dir)
    c_tools = _extract_tool_descriptions_yaml(cand_dir)
    tunable_files.append(
        {
            "path": "manifest.yaml (tool_schemas)",
            "category": "tool_descriptions",
            "changed": b_tools != c_tools,
            "left_text": b_tools,
            "right_text": c_tools,
            "rows": compute_side_by_side_rows(b_tools, c_tools),
        }
    )

    # 2. Protected files — strictly read-only & digest-checked as unchanged
    protected_files: list[dict[str, Any]] = []
    all_protected_unchanged = base_bundle.protected_digest == cand_bundle.protected_digest
    for rel in PROTECTED_REL_PATHS:
        b_p = base_dir / rel
        c_p = cand_dir / rel
        b_txt = b_p.read_text(encoding="utf-8") if b_p.exists() else ""
        c_txt = c_p.read_text(encoding="utf-8") if c_p.exists() else ""
        b_dig = _sha256_text(b_txt)
        c_dig = _sha256_text(c_txt)
        unchanged = b_dig == c_dig
        if not unchanged:
            all_protected_unchanged = False
        protected_files.append(
            {
                "path": rel,
                "read_only": True,
                "unchanged": unchanged,
                "baseline_digest": b_dig[:16],
                "candidate_digest": c_dig[:16],
                "content": b_txt,
            }
        )

    # 3. Evaluation provenance: per-task paired deltas + patch->trace->explanation links + gate verdict
    per_task_deltas: list[dict[str, Any]] = []
    patch_links: list[dict[str, Any]] = []
    promotion_dict: dict[str, Any] | None = None
    promoted_version: str | None = None

    rep_path = cand_dir / "fixer_report.json"
    if rep_path.exists():
        rep = FixerRunReport.model_validate_json(rep_path.read_text(encoding="utf-8"))
        promotion_dict = rep.promotion.model_dump(mode="json")
        promoted_version = rep.promoted_version

        base_by_tid = {ts.task_id: ts for ts in rep.val_baseline.task_stats}
        cand_by_tid = {ts.task_id: ts for ts in rep.val_candidate.task_stats}
        for tid in sorted(set(base_by_tid) & set(cand_by_tid)):
            b_ts = base_by_tid[tid]
            c_ts = cand_by_tid[tid]
            b_vals = [t.cumulative_reward for t in b_ts.trials if not t.invalidated]
            c_vals = [t.cumulative_reward for t in c_ts.trials if not t.invalidated]
            b_mean = round(statistics.mean(b_vals), 4) if b_vals else 0.0
            c_mean = round(statistics.mean(c_vals), 4) if c_vals else 0.0
            trial_diffs = [
                c_vals[i] - b_vals[i] for i in range(min(len(b_vals), len(c_vals)))
            ]
            lo, hi, _ = paired_bootstrap_ci(trial_diffs, n_resamples=400) if trial_diffs else (0.0, 0.0, 0.0)
            per_task_deltas.append(
                {
                    "task_id": tid,
                    "category": b_ts.category,
                    "baseline_mean": b_mean,
                    "candidate_mean": c_mean,
                    "delta": round(c_mean - b_mean, 4),
                    "ci_lower_90": round(lo, 4),
                    "ci_upper_90": round(hi, 4),
                }
            )

        # Build trace -> failing verifier explanations map from train_baseline
        trace_explanations: dict[str, list[dict[str, Any]]] = {}
        for ts in rep.train_baseline.task_stats:
            for tr in ts.trials:
                failed_details = [
                    {
                        "verifier_id": vid,
                        "score": tr.verifier_scores.get(vid, 0.0),
                        "explanation": tr.explanations.get(vid, ""),
                    }
                    for vid in tr.failed_verifiers
                ]
                trace_explanations[tr.trace_id] = failed_details

        for patch in rep.patches_applied:
            linked_traces = []
            for tid in patch.target_trace_ids:
                linked_traces.append(
                    {
                        "trace_id": tid,
                        "verifier_explanations": trace_explanations.get(tid, []),
                    }
                )
            patch_links.append(
                {
                    "tool_name": patch.tool_name,
                    "arguments": patch.arguments,
                    "rationale": patch.rationale,
                    "summary": patch.summary,
                    "requires_human_review": patch.requires_human_review,
                    "linked_traces": linked_traces,
                }
            )

    return {
        "agent_id": base_bundle.manifest.agent_id,
        "baseline_version": baseline_version,
        "candidate_run_id": candidate_run_id,
        "promoted_version": promoted_version,
        "baseline_evaluator_digest": base_bundle.protected_digest,
        "candidate_evaluator_digest": cand_bundle.protected_digest,
        "protected_unchanged": all_protected_unchanged,
        "tunable_files": tunable_files,
        "protected_files": protected_files,
        "per_task_deltas": per_task_deltas,
        "patch_links": patch_links,
        "promotion": promotion_dict,
    }
