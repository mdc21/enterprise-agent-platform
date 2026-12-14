"""Dynamic Entry-Point Agent Registry (Phase 4 Wave A — Item A1).

Discovers agents via the `eval_framework.agents` Python entry-point group so
adding a new domain agent requires ZERO edits to `eval_framework/`, `interface/`,
`agentctl`, or CI workflows.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval_framework.adapters.base import EnvironmentAdapter
from eval_framework.contracts import AgentTurnCallback, OfflineAgentExecutor
from eval_framework.fixer_tools import FixerToolRegistry
from eval_framework.llm_gateway import LLMGateway
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.schemas import AgentBundle, HITLApprovalRecord, UserContext
from eval_framework.verifier_engine import VerifierRegistry

logger = logging.getLogger(__name__)

AGENT_ENTRY_POINT_GROUP = "eval_framework.agents"


@dataclass
class AgentPlugin:
    """Standard registration descriptor returned by every `eval_framework.agents` entry point."""

    agent_id: str
    agent_dir: Path
    datasets_dir: Path
    description: str
    load_bundle: Callable[[str, Path | None], AgentBundle]
    create_adapter: Callable[[AgentBundle, str | None], EnvironmentAdapter]
    create_offline_executor: Callable[
        [LLMGateway, OnlineGateMiddleware | None], OfflineAgentExecutor
    ]
    create_online_runner: Callable[
        [AgentBundle, LLMGateway, OnlineGateMiddleware, UserContext, dict[str, Any]],
        AgentTurnCallback,
    ]
    build_verifier_registry: Callable[[LLMGateway, AgentBundle], VerifierRegistry]
    build_fixer_registry: Callable[[], FixerToolRegistry]
    execute_approved_tool: Callable[[HITLApprovalRecord], Any] | None = None
    ingest: Callable[[AgentBundle, str | None, str | None], dict[str, Any]] | None = None


def _load_object_from_spec(spec: str) -> Any:
    """Import and invoke a 'module.path:factory' entry-point string."""
    module_path, _, attr = spec.partition(":")
    mod = importlib.import_module(module_path.strip())
    obj = getattr(mod, attr.strip()) if attr else mod
    return obj() if callable(obj) else obj


def _parse_local_pyproject_entry_points(pyproject_path: Path) -> dict[str, str]:
    """Read `[project.entry-points."eval_framework.agents"]` from a local dev checkout."""
    if not pyproject_path.exists():
        return {}
    text = pyproject_path.read_text(encoding="utf-8")
    header_pat = re.compile(
        r'^\[project\.entry-points\."eval_framework\.agents"\]\s*$', re.MULTILINE
    )
    m = header_pat.search(text)
    if not m:
        return {}
    rest = text[m.end() :]
    next_table = re.search(r"^\[", rest, flags=re.MULTILINE)
    section = rest[: next_table.start()] if next_table else rest

    found: dict[str, str] = {}
    for line in section.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        key = k.strip().strip('"').strip("'")
        val = v.strip().strip('"').strip("'")
        if key and val:
            found[key] = val
    return found


class AgentRegistry:
    """Registry discovering and resolving AgentPlugins without hardcoding agent IDs."""

    def __init__(self, *, auto_discover: bool = True, repo_root: Path | None = None) -> None:
        self._plugins: dict[str, AgentPlugin] = {}
        self._repo_root = repo_root or Path.cwd()
        if auto_discover:
            self.discover()

    def register(self, plugin: AgentPlugin) -> None:
        self._plugins[plugin.agent_id] = plugin

    def unregister(self, agent_id: str) -> None:
        self._plugins.pop(agent_id, None)

    def get(self, agent_id: str) -> AgentPlugin:
        if agent_id not in self._plugins:
            raise KeyError(
                f"Unknown agent_id '{agent_id}'. Registered agents: {sorted(self._plugins.keys())}"
            )
        return self._plugins[agent_id]

    def has(self, agent_id: str) -> bool:
        return agent_id in self._plugins

    def list_ids(self) -> list[str]:
        return sorted(self._plugins.keys())

    def list_plugins(self) -> list[AgentPlugin]:
        return [self._plugins[k] for k in self.list_ids()]

    def discover(self) -> int:
        """Discover plugins from installed entry points, env override, and local pyproject.toml."""
        discovered = 0

        # 1. Standard Python entry_points (works for any pip-installed external agent package!)
        try:
            eps = importlib.metadata.entry_points(group=AGENT_ENTRY_POINT_GROUP)
        except TypeError:
            eps = importlib.metadata.entry_points().get(AGENT_ENTRY_POINT_GROUP, ())

        for ep in eps:
            try:
                loaded = ep.load()
                plugin = loaded() if callable(loaded) else loaded
                if isinstance(plugin, AgentPlugin):
                    self.register(plugin)
                    discovered += 1
            except Exception as exc:  # noqa: BLE001 - faulty optional plugin must not break registry
                logger.warning("Failed to load agent entry point '%s': %s", ep.name, exc)

        # 2. Local checkout fallback: parse `[project.entry-points."eval_framework.agents"]`
        # so dev checkouts work seamlessly before `pip install -e .` is re-run.
        for name, spec in _parse_local_pyproject_entry_points(
            self._repo_root / "pyproject.toml"
        ).items():
            if name in self._plugins:
                continue
            try:
                plugin = _load_object_from_spec(spec)
                if isinstance(plugin, AgentPlugin):
                    self.register(plugin)
                    discovered += 1
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to load local pyproject agent '%s': %s", name, exc)

        # 3. Optional runtime env override: EVAL_AGENT_PLUGINS="pkg.mod:get_plugin,..."
        env_specs = os.getenv("EVAL_AGENT_PLUGINS", "").strip()
        if env_specs:
            for raw in env_specs.split(","):
                spec = raw.strip()
                if not spec:
                    continue
                try:
                    plugin = _load_object_from_spec(spec)
                    if isinstance(plugin, AgentPlugin):
                        self.register(plugin)
                        discovered += 1
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to load env agent plugin '%s': %s", spec, exc)

        return discovered
