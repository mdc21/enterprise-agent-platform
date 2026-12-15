"""Immutable Version Registry with active.yaml alias, history, promotion, and rollback.

Implements Phase 3.5 Wave 2 Item 6:
- Candidates live strictly under `<agent_dir>/candidates/<run_id>/`, NEVER in `versions/`.
- `versions/vN/` directories are strictly immutable once created.
- Runtime resolves the active version exclusively via `<agent_dir>/active.yaml`.
- Rollback is a single alias change in `active.yaml` with full history and audit event.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from eval_framework.auth import validate_version_id
from eval_framework.schemas import AgentBundle, utc_now_iso
from eval_framework.trace_store import TraceStore


class ActiveAliasHistoryEntry(BaseModel):
    version: str
    action: Literal["initialize", "promote", "rollback", "human_override_promote"]
    actor_id: str
    approved_by: str = ""
    timestamp: str = Field(default_factory=utc_now_iso)
    reason: str = ""
    source_candidate: str | None = None
    evaluator_digest: str = ""


class ActiveAliasConfig(BaseModel):
    """Schema of `<agent_dir>/active.yaml` — the sole runtime version resolver."""

    agent_id: str
    active_version: str
    updated_at: str = Field(default_factory=utc_now_iso)
    updated_by: str = "system"
    history: list[ActiveAliasHistoryEntry] = Field(default_factory=list)


class VersionRegistry:
    """Control-plane manager for immutable `versions/`, isolated `candidates/`, and `active.yaml`."""

    def __init__(self, agent_dir: Path | str) -> None:
        self.agent_dir = Path(agent_dir).resolve()
        self.versions_dir = self.agent_dir / "versions"
        self.candidates_dir = self.agent_dir / "candidates"
        self.active_path = self.agent_dir / "active.yaml"

    def read_active_config(self) -> ActiveAliasConfig:
        if not self.active_path.exists():
            raise FileNotFoundError(
                f"Active version alias not found at {self.active_path}. "
                "Initialize active.yaml before resolving runtime versions."
            )
        raw = yaml.safe_load(self.active_path.read_text(encoding="utf-8")) or {}
        cfg = ActiveAliasConfig.model_validate(raw)
        validate_version_id(cfg.active_version)
        return cfg

    def write_active_config(self, cfg: ActiveAliasConfig) -> Path:
        validate_version_id(cfg.active_version)
        self.agent_dir.mkdir(parents=True, exist_ok=True)
        self.active_path.write_text(
            yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
        )
        return self.active_path

    def resolve_active_version(self) -> str:
        return self.read_active_config().active_version

    def list_versions(self) -> list[str]:
        if not self.versions_dir.exists():
            return []
        found = []
        for child in self.versions_dir.iterdir():
            if child.is_dir() and re.fullmatch(r"v\d+", child.name):
                found.append(child.name)
        return sorted(found, key=lambda v: int(v[1:]))

    def load_version(self, version: str | None = None) -> AgentBundle:
        """Load an immutable version bundle (resolves active.yaml if version is None or 'active')."""
        target_ver = (
            self.resolve_active_version()
            if version is None or version.strip().lower() == "active"
            else validate_version_id(version)
        )
        bundle_dir = (self.versions_dir / target_ver).resolve()
        if bundle_dir.parent != self.versions_dir.resolve():
            raise ValueError(f"Version path traversal blocked: '{target_ver}'")
        if not bundle_dir.exists():
            raise FileNotFoundError(f"Immutable version '{target_ver}' not found at {bundle_dir}")
        return AgentBundle.from_dir(bundle_dir)

    def allocate_next_version(self) -> str:
        existing = self.list_versions()
        if not existing:
            return "v1"
        max_num = max(int(v[1:]) for v in existing)
        return f"v{max_num + 1}"

    def allocate_candidate_dir(self, run_id: str) -> Path:
        """Allocate an isolated candidate directory strictly under `candidates/<run_id>/`."""
        cleaned = run_id.strip()
        if not cleaned or not re.fullmatch(r"[A-Za-z0-9._-]+", cleaned) or ".." in cleaned:
            raise ValueError(f"Invalid candidate run_id '{run_id}': must be a safe identifier.")
        cand_root = self.candidates_dir.resolve()
        target = (cand_root / cleaned).resolve()
        if target.parent != cand_root:
            raise ValueError(f"Candidate path traversal blocked: '{run_id}'")
        target.mkdir(parents=True, exist_ok=True)
        return target

    def promote_candidate(
        self,
        candidate_dir: Path | str,
        *,
        actor_id: str,
        reason: str,
        human_override: bool = False,
        trace_store: TraceStore | None = None,
    ) -> str:
        """Promote a validated candidate from `candidates/<run_id>/` into immutable `versions/vN+1/`."""
        cand_path = Path(candidate_dir).resolve()
        if not (cand_path / "manifest.yaml").exists():
            raise FileNotFoundError(f"Candidate bundle manifest not found at {cand_path}")

        cand_bundle = AgentBundle.from_dir(cand_path)
        new_version = self.allocate_next_version()
        dest_dir = self.versions_dir / new_version
        if dest_dir.exists():
            raise FileExistsError(
                f"Immutability violation: version '{new_version}' already exists at {dest_dir}."
            )

        # Stamp immutable version tag into the promoted bundle copy
        stamped = cand_bundle.model_copy(
            update={
                "manifest": cand_bundle.manifest.model_copy(update={"version": new_version})
            }
        )
        stamped.save_to_dir(dest_dir)
        # Preserve audit_report.md alongside the promoted version if present
        src_audit = cand_path / "audit_report.md"
        if src_audit.exists():
            shutil.copy2(src_audit, dest_dir / "audit_report.md")

        now_iso = utc_now_iso()
        action: Literal["promote", "human_override_promote"] = (
            "human_override_promote" if human_override else "promote"
        )
        entry = ActiveAliasHistoryEntry(
            version=new_version,
            action=action,
            actor_id=actor_id,
            approved_by=actor_id,
            timestamp=now_iso,
            reason=reason,
            source_candidate=str(cand_path),
            evaluator_digest=stamped.protected_digest,
        )

        if self.active_path.exists():
            active_cfg = self.read_active_config()
            updated_cfg = active_cfg.model_copy(
                update={
                    "active_version": new_version,
                    "updated_at": now_iso,
                    "updated_by": actor_id,
                    "history": [*active_cfg.history, entry],
                }
            )
        else:
            updated_cfg = ActiveAliasConfig(
                agent_id=stamped.manifest.agent_id,
                active_version=new_version,
                updated_at=now_iso,
                updated_by=actor_id,
                history=[entry],
            )

        self.write_active_config(updated_cfg)
        if trace_store is not None:
            trace_store.log_audit_event(
                "version_promoted",
                {
                    "agent_id": stamped.manifest.agent_id,
                    "new_version": new_version,
                    "actor_id": actor_id,
                    "approved_by": actor_id,
                    "action": action,
                    "reason": reason,
                    "source_candidate": str(cand_path),
                    "evaluator_digest": stamped.protected_digest,
                },
            )
        return new_version

    def rollback(
        self,
        target_version: str,
        *,
        actor_id: str,
        reason: str,
        trace_store: TraceStore | None = None,
    ) -> str:
        """Roll back `active.yaml` to an existing immutable version with an audit event."""
        validated = validate_version_id(target_version)
        target_dir = self.versions_dir / validated
        if not (target_dir / "manifest.yaml").exists():
            raise FileNotFoundError(
                f"Cannot roll back: immutable version '{validated}' does not exist at {target_dir}."
            )

        active_cfg = self.read_active_config()
        previous_version = active_cfg.active_version
        target_bundle = AgentBundle.from_dir(target_dir)
        now_iso = utc_now_iso()

        entry = ActiveAliasHistoryEntry(
            version=validated,
            action="rollback",
            actor_id=actor_id,
            approved_by=actor_id,
            timestamp=now_iso,
            reason=reason,
            evaluator_digest=target_bundle.protected_digest,
        )
        updated_cfg = active_cfg.model_copy(
            update={
                "active_version": validated,
                "updated_at": now_iso,
                "updated_by": actor_id,
                "history": [*active_cfg.history, entry],
            }
        )
        self.write_active_config(updated_cfg)

        if trace_store is not None:
            trace_store.log_audit_event(
                "version_rollback",
                {
                    "agent_id": active_cfg.agent_id,
                    "from_version": previous_version,
                    "to_version": validated,
                    "actor_id": actor_id,
                    "approved_by": actor_id,
                    "reason": reason,
                    "evaluator_digest": target_bundle.protected_digest,
                },
            )
        return validated
