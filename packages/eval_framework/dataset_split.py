"""Deterministic stable-hash Train / Validation & 3-Way Train / Dev / Test dataset splitters.

Preserves Wave 2 Item 9 (`assign_stable_split` 70/30) and adds Phase 5 WS3 Item R3.1
(`assign_three_way_split` 60/20/20 + test-set attempt budget tracker).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel


class TestSetBudgetExhaustedError(RuntimeError):
    """Raised when attempting a locked test-set evaluation past max_attempts (R3.1)."""

    __test__ = False
    error_code: str = "test_budget_exhausted"


def migrate_two_way_to_three_way(
    train_tasks: list[dict[str, Any]],
    val_tasks: list[dict[str, Any]],
    *,
    salt: str = "enterprise-agent-platform-v5-mig",
) -> dict[str, Any]:
    """Losslessly migrate a 70/30 dataset to 60/20/20 (val -> test; train -> train/dev) (R3.1)."""
    migrated_test = [dict(t) for t in val_tasks]
    migrated_train: list[dict[str, Any]] = []
    migrated_dev: list[dict[str, Any]] = []
    for t in train_tasks:
        tid = str(t.get("id") or t.get("task_id") or "")
        digest = hashlib.sha256(f"{salt}:{tid}".encode()).digest()
        bucket = int.from_bytes(digest[:4], "big") % 100
        # 25% of historical 70% train becomes dev (70% * 25% ≈ 17.5–20%), preserving test exactness
        if bucket < 28:
            migrated_dev.append(dict(t))
        else:
            migrated_train.append(dict(t))
    canonical = json.dumps(
        {"train": migrated_train, "dev": migrated_dev, "test": migrated_test},
        sort_keys=True,
        default=str,
    )
    return {
        "train": migrated_train,
        "dev": migrated_dev,
        "test": migrated_test,
        "total": len(migrated_train) + len(migrated_dev) + len(migrated_test),
        "dataset_digest": hashlib.sha256(canonical.encode()).hexdigest(),
    }


def assign_stable_split(
    task_id: str,
    *,
    val_ratio: float = 0.30,
    salt: str = "enterprise-agent-platform-v2",
) -> Literal["train", "val"]:
    """Deterministically assign a task_id to 'train' or 'val' using SHA-256 hashing.

    Adding new tasks never reshuffles existing task assignments between train and val.
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")
    digest = hashlib.sha256(f"{salt}:{task_id.strip()}".encode()).digest()
    bucket = int.from_bytes(digest[:4], "big") % 10_000
    return "val" if bucket < round(val_ratio * 10_000) else "train"


def assign_three_way_split(
    task_id: str,
    *,
    train_ratio: float = 0.60,
    dev_ratio: float = 0.20,
    salt: str = "enterprise-agent-platform-v5",
) -> Literal["train", "dev", "test"]:
    """Deterministically assign a task_id to 'train', 'dev', or 'test' (default 60/20/20, R3.1)."""
    if train_ratio <= 0.0 or dev_ratio <= 0.0 or (train_ratio + dev_ratio) >= 1.0:
        raise ValueError(
            f"Invalid 3-way split ratios train={train_ratio}, dev={dev_ratio}: must sum < 1.0."
        )
    digest = hashlib.sha256(f"{salt}:{task_id.strip()}".encode()).digest()
    bucket = int.from_bytes(digest[:4], "big") % 10_000
    train_cut = round(train_ratio * 10_000)
    dev_cut = train_cut + round(dev_ratio * 10_000)
    if bucket < train_cut:
        return "train"
    if bucket < dev_cut:
        return "dev"
    return "test"


class TestSetBudgetState(BaseModel):
    """Tracks attempts against the locked test split before rotation/extension is required (R3.1)."""

    __test__ = False

    test_set_version: str = "ts-v1"
    attempts_used: int = 0
    max_attempts: int = 5
    propose_only: bool = False

    def record_attempt(self) -> TestSetBudgetState:
        next_attempts = self.attempts_used + 1
        return self.model_copy(
            update={
                "attempts_used": next_attempts,
                "propose_only": next_attempts >= self.max_attempts,
            }
        )

    def can_promote(self) -> bool:
        return not self.propose_only and self.attempts_used < self.max_attempts

    def require_attempt_budget(self) -> None:
        if not self.can_promote():
            raise TestSetBudgetExhaustedError(
                f"test_budget_exhausted: {self.attempts_used}/{self.max_attempts} attempts "
                f"used for '{self.test_set_version}'; rotate or extend test set."
            )

    def rotate(self, new_version: str) -> TestSetBudgetState:
        return TestSetBudgetState(
            test_set_version=new_version,
            attempts_used=0,
            max_attempts=self.max_attempts,
            propose_only=False,
        )
