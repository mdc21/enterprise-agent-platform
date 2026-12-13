"""Cryptographic provenance utilities for traces, evaluations, benchmarks, and audit reports.

Computes deterministic SHA-256 digests over datasets, judge configurations/prompts,
and resolves the current Git commit SHA without coupling to any domain or UI package.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

from eval_framework.schemas import AgentBundle, BenchmarkTask


@lru_cache(maxsize=8)
def get_git_sha(repo_root: str | None = None) -> str:
    """Return current HEAD commit SHA (or 'unknown' if outside a git worktree)."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root or str(Path.cwd()),
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
        sha = res.stdout.strip()
        return sha or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def compute_dataset_hash(tasks: list[BenchmarkTask]) -> str:
    """Deterministic SHA-256 digest of a benchmark task suite."""
    canonical = json.dumps(
        [t.model_dump(mode="json") for t in tasks],
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def compute_judge_prompt_hash(
    bundle: AgentBundle,
    *,
    verifier_rubrics: dict[str, Any] | None = None,
) -> str:
    """Deterministic SHA-256 digest of judge model routing + verifier specs/rubrics."""
    payload = {
        "fast_judge_model": bundle.manifest.model_routing.fast_judge_model,
        "cross_model_judge_model": bundle.manifest.model_routing.cross_model_judge_model,
        "verifiers": [v.model_dump(mode="json") for v in bundle.protected_policy.verifiers or bundle.verifiers],
        "rubrics": verifier_rubrics or {},
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def get_judge_models(bundle: AgentBundle) -> list[str]:
    """Return deduplicated list of configured LLM judge models for an AgentBundle."""
    models = [
        bundle.manifest.model_routing.fast_judge_model,
        bundle.manifest.model_routing.cross_model_judge_model,
    ]
    return list(dict.fromkeys(m for m in models if m))
