"""EphemeralSandboxAdapter — Per-Trial Isolated DB / Container Sandbox (Phase 4 Wave E — E2).

Proves the async `EnvironmentAdapter` lifecycle from Wave A2 (`asetup`, `aget_tools`,
side-effect-free `acapture_state`, `ateardown`):
- `mode="sqlite_ephemeral"` (zero-infra default): provisions a brand-new temporary SQLite
  database per trial in `asetup()`, executes schema + seed callbacks, snapshots tables
  read-only in `acapture_state()`, and permanently deletes the temporary database directory
  in `ateardown()`.
- `mode="docker"` (optional container mode): launches an ephemeral pinned non-root Docker
  container (`--network=none`) per trial in `asetup()` and force-removes it in `ateardown()`.
"""

from __future__ import annotations

import asyncio
import shutil
import sqlite3
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from eval_framework.adapters.base import EnvironmentAdapter

SandboxMode = Literal["sqlite_ephemeral", "docker"]


class EphemeralSandboxAdapter(EnvironmentAdapter):
    """Async per-trial ephemeral sandbox adapter (SQLite DB or Docker container)."""

    supports_dry_run: bool = True

    def __init__(
        self,
        *,
        mode: SandboxMode = "sqlite_ephemeral",
        schema_sql: str = "",
        seed_fn: Callable[[sqlite3.Connection, dict[str, Any]], None] | None = None,
        tools_factory: Callable[[Path], dict[str, Callable[..., Any]]] | None = None,
        snapshot_tables: tuple[str, ...] = (),
        docker_image: str = "python:3.11.11-slim",
    ) -> None:
        self.mode: SandboxMode = mode
        self.schema_sql = schema_sql
        self._seed_fn = seed_fn
        self._tools_factory = tools_factory
        self.snapshot_tables = snapshot_tables
        self.docker_image = docker_image

        self.sandbox_dir: Path | None = None
        self.db_path: Path | None = None
        self.container_id: str | None = None
        self._seed_config: dict[str, Any] = {}
        self._torn_down: bool = False

    def _setup_sqlite_sync(self, seed_config: dict[str, Any]) -> None:
        self.sandbox_dir = Path(tempfile.mkdtemp(prefix="eval_sandbox_"))
        self.db_path = self.sandbox_dir / "ephemeral.db"
        self._torn_down = False
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            if self.schema_sql:
                conn.executescript(self.schema_sql)
            if self._seed_fn is not None:
                self._seed_fn(conn, seed_config)
            conn.commit()

    def _capture_sqlite_sync(self) -> dict[str, Any]:
        if self.db_path is None or not self.db_path.exists():
            return {"mode": self.mode, "exists": False, "tables": {}}
        tables_out: dict[str, list[dict[str, Any]]] = {}
        with sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True) as conn:
            conn.row_factory = sqlite3.Row
            if self.snapshot_tables:
                names = list(self.snapshot_tables)
            else:
                rows = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' "
                    "AND name NOT LIKE 'sqlite_%' ORDER BY name ASC"
                ).fetchall()
                names = [str(r["name"]) for r in rows]
            for tbl in names:
                rows = conn.execute(f'SELECT * FROM "{tbl}"').fetchall()
                tables_out[tbl] = [dict(r) for r in rows]
        return {
            "mode": self.mode,
            "db_name": self.db_path.name,
            "tables": tables_out,
        }

    def _teardown_sqlite_sync(self) -> None:
        if self.sandbox_dir is not None and self.sandbox_dir.exists():
            shutil.rmtree(self.sandbox_dir, ignore_errors=True)
        self._torn_down = True

    async def asetup(self, seed_config: dict[str, Any]) -> None:
        self._seed_config = dict(seed_config)
        if self.mode == "sqlite_ephemeral":
            await asyncio.to_thread(self._setup_sqlite_sync, self._seed_config)
            return

        if ":" not in self.docker_image or self.docker_image.endswith(":latest"):
            raise ValueError(
                f"EphemeralSandboxAdapter requires a pinned image tag, got '{self.docker_image}'."
            )
        proc = await asyncio.create_subprocess_exec(
            "docker",
            "run",
            "-d",
            "--rm",
            "--network=none",
            "--user",
            "10001:10001",
            self.docker_image,
            "sleep",
            "300",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to start Docker sandbox: {stderr.decode().strip()}")
        self.container_id = stdout.decode().strip()
        self._torn_down = False

    async def aget_tools(self) -> dict[str, Callable[..., Any]]:
        if self.mode == "sqlite_ephemeral":
            if self.db_path is None:
                raise RuntimeError("EphemeralSandboxAdapter.asetup() must be called before aget_tools().")
            if self._tools_factory is not None:
                return self._tools_factory(self.db_path)
            return {"inspect_tables": lambda: self._capture_sqlite_sync()["tables"]}
        return {
            "sandbox_info": lambda: {
                "mode": "docker",
                "container_id": self.container_id,
                "image": self.docker_image,
            }
        }

    async def acapture_state(self) -> dict[str, Any]:
        if self.mode == "sqlite_ephemeral":
            return await asyncio.to_thread(self._capture_sqlite_sync)
        return {
            "mode": "docker",
            "container_id": self.container_id,
            "image": self.docker_image,
            "torn_down": self._torn_down,
        }

    async def ateardown(self) -> None:
        if self.mode == "sqlite_ephemeral":
            await asyncio.to_thread(self._teardown_sqlite_sync)
            return
        if self.container_id:
            proc = await asyncio.create_subprocess_exec(
                "docker",
                "rm",
                "-f",
                self.container_id,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await proc.communicate()
            self.container_id = None
        self._torn_down = True

    # Sync shims
    def setup(self, seed_config: dict[str, Any]) -> None:
        self._seed_config = dict(seed_config)
        if self.mode == "sqlite_ephemeral":
            self._setup_sqlite_sync(self._seed_config)
        else:
            asyncio.run(self.asetup(seed_config))

    def get_tools(self) -> dict[str, Callable[..., Any]]:
        if self.mode == "sqlite_ephemeral" and self.db_path is not None and self._tools_factory is not None:
            return self._tools_factory(self.db_path)
        return asyncio.run(self.aget_tools())

    def capture_state(self) -> dict[str, Any]:
        if self.mode == "sqlite_ephemeral":
            return self._capture_sqlite_sync()
        return asyncio.run(self.acapture_state())

    def teardown(self) -> None:
        if self.mode == "sqlite_ephemeral":
            self._teardown_sqlite_sync()
        else:
            asyncio.run(self.ateardown())
