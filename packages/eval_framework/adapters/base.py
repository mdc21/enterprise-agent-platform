"""Pluggable EnvironmentAdapter contract (Tech Spec Section 3.C).

Standardizes offline test environments (RAG Snapshot, API Mock, Ephemeral Sandbox)
behind three lifecycle methods: setup(task_seed), get_tools(), and capture_state().
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any


class EnvironmentAdapter(ABC):
    """Domain-agnostic interface for isolated offline evaluation environments."""

    @abstractmethod
    def setup(self, task_seed: dict[str, Any]) -> None:
        """Initialize or reset the environment from a deterministic task seed."""

    @abstractmethod
    def get_tools(self) -> dict[str, Callable[..., Any]]:
        """Return tool callables bound to the isolated sandbox/snapshot environment."""

    @abstractmethod
    def capture_state(self) -> dict[str, Any]:
        """Export final environment state for post-run verification, then tear down."""

    def teardown(self) -> None:
        """Optional explicit cleanup hook (also invoked automatically by capture_state)."""
