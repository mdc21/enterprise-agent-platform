"""Formal Platform Interface Contracts (Phase 4 Wave A — Item A2).

Defines runtime-checkable `typing.Protocol` contracts for:
- `AgentTurnCallback`: online gated agent turn execution callback
- `OfflineAgentExecutor`: offline benchmark/fixer agent executor
- `JobQueue`: decoupled async worker queue carrying trace IDs (never raw payloads)
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Protocol, runtime_checkable

from eval_framework.schemas import AgentBundle, BenchmarkTask, ExecutionBundle


@runtime_checkable
class AgentTurnCallback(Protocol):
    """Formal async protocol for executing a single online agent turn."""

    async def __call__(
        self,
        task_input: str,
        feedback: str | None,
        attempt: int,
    ) -> ExecutionBundle: ...


@runtime_checkable
class OfflineAgentExecutor(Protocol):
    """Formal async protocol for executing an agent against isolated adapter tools."""

    async def __call__(
        self,
        agent_bundle: AgentBundle,
        task: BenchmarkTask,
        tools: dict[str, Callable[..., Any]],
    ) -> ExecutionBundle: ...


@runtime_checkable
class JobQueue(Protocol):
    """Minimal async job-queue contract (queues carry IDs/metadata, never unredacted payloads)."""

    async def enqueue(self, job_type: str, ref_id: str, metadata: dict[str, Any] | None = None) -> str: ...

    async def drain(self) -> None: ...


class InProcessJobQueue:
    """Zero-infra default in-process asyncio JobQueue (carries only IDs + metadata)."""

    def __init__(self, handler: Callable[[str, str, dict[str, Any]], Awaitable[Any]]) -> None:
        import asyncio

        self._handler = handler
        self._tasks: set[asyncio.Task[Any]] = set()
        self._counter = 0

    async def enqueue(
        self, job_type: str, ref_id: str, metadata: dict[str, Any] | None = None
    ) -> str:
        import asyncio

        self._counter += 1
        job_id = f"inproc-{self._counter}"
        meta = dict(metadata or {})
        task = asyncio.create_task(self._handler(job_type, ref_id, meta))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job_id

    async def drain(self) -> None:
        import asyncio

        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)
