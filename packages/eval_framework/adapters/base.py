"""Pluggable Async EnvironmentAdapter Contract (Phase 4 Wave A — Item A2).

Standardizes isolated offline evaluation environments (RAG Snapshot, API Mock,
Ephemeral Sandbox) with:
- Explicit async lifecycle: `asetup(task_seed)` -> `aget_tools()` -> `acapture_state()` -> `ateardown()`
- Side-effect-free `capture_state()` / `acapture_state()` (never tears down state!)
- Built-in sync shim so existing synchronous adapters remain 100% compatible.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any


class EnvironmentAdapter(ABC):
    """Domain-agnostic interface for isolated offline evaluation environments.

    Subclasses implement either the sync methods (`setup`, `get_tools`, `capture_state`,
    `teardown`) OR override the async methods (`asetup`, `aget_tools`, `acapture_state`,
    `ateardown`) directly. `capture_state()` MUST be side-effect-free (idempotent reads);
    cleanup belongs strictly in `teardown()` / `ateardown()`.
    """

    supports_dry_run: bool = False

    @abstractmethod
    def setup(self, task_seed: dict[str, Any]) -> None:
        """Initialize or reset the environment from a deterministic task seed."""

    @abstractmethod
    def get_tools(self) -> dict[str, Callable[..., Any]]:
        """Return tool callables bound to the isolated sandbox/snapshot environment."""

    @abstractmethod
    def capture_state(self) -> dict[str, Any]:
        """Export current environment state for verification WITHOUT tearing down state."""

    def teardown(self) -> None:
        """Explicit cleanup hook invoked after state capture."""

    # ------------------------------------------------------------------
    # Async Lifecycle Interface (sync shim delegates off the event loop)
    # ------------------------------------------------------------------

    async def asetup(self, task_seed: dict[str, Any]) -> None:
        await asyncio.to_thread(self.setup, task_seed)

    async def aget_tools(self) -> dict[str, Callable[..., Any]]:
        return self.get_tools()

    async def acapture_state(self) -> dict[str, Any]:
        return await asyncio.to_thread(self.capture_state)

    async def ateardown(self) -> None:
        await asyncio.to_thread(self.teardown)


class SyncEnvironmentAdapterShim(EnvironmentAdapter):
    """Explicit adapter shim wrapping any legacy synchronous EnvironmentAdapter object."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def setup(self, task_seed: dict[str, Any]) -> None:
        self._inner.setup(task_seed)

    def get_tools(self) -> dict[str, Callable[..., Any]]:
        return self._inner.get_tools()

    def capture_state(self) -> dict[str, Any]:
        return self._inner.capture_state()

    def teardown(self) -> None:
        if hasattr(self._inner, "teardown"):
            self._inner.teardown()
