"""Deterministic stable-hash Train / Validation dataset splitter (Phase 3.5 Wave 2 Item 9)."""

from __future__ import annotations

import hashlib
from typing import Literal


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
