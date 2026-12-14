"""Checkpointer Wired to the TraceStore `approvals` Table for HITL Resume (Wave E — Item E1).

Persists graph thread state when `GatedToolNode` raises a HITL `interrupt()`, linking
`approval_id -> checkpoint` so once an authorized approver approves the halted action
in the HITL Inbox (`approvals` table), the graph resumes from its exact interrupted node
and executes the approved action exactly once with its deterministic idempotency key.
"""

from __future__ import annotations

import copy
import json
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from eval_framework.schemas import HITLApprovalRecord, utc_now_iso
from eval_framework.trace_store import TraceStore


@dataclass
class GraphCheckpoint:
    """Serializable snapshot of a LangGraph thread paused at a HITL interrupt."""

    thread_id: str
    approval_id: str
    next_node: str
    state: dict[str, Any]
    interrupt_payload: dict[str, Any]
    created_at: str = field(default_factory=utc_now_iso)
    resumed: bool = False


class ApprovalTableCheckpointer:
    """Persistent checkpointer wired directly to `TraceStore.approvals` for four-eyes HITL resume.

    Persists checkpoints in an auxiliary SQLite table inside the attached store directory (when
    available) so HITL interrupts survive process restarts and new checkpointer instances cleanly.
    """

    def __init__(self, trace_store: TraceStore) -> None:
        self.trace_store = trace_store
        self._by_thread: dict[str, GraphCheckpoint] = {}
        self._by_approval: dict[str, str] = {}
        self._db_path = self._resolve_db_path(trace_store)
        if self._db_path is not None:
            self._init_db(self._db_path)

    @staticmethod
    def _resolve_db_path(store: TraceStore) -> Path | None:
        store_dir = getattr(store, "store_dir", None)
        if store_dir is None:
            return None
        return Path(store_dir) / "langgraph_checkpoints.db"

    @staticmethod
    def _init_db(db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS graph_checkpoints (
                    thread_id TEXT PRIMARY KEY,
                    approval_id TEXT UNIQUE NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _persist(self, ckpt: GraphCheckpoint) -> None:
        if self._db_path is None:
            return
        payload = json.dumps(asdict(ckpt), default=str)
        with sqlite3.connect(str(self._db_path)) as conn:
            conn.execute(
                """
                INSERT INTO graph_checkpoints (thread_id, approval_id, payload_json)
                VALUES (?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    approval_id = excluded.approval_id,
                    payload_json = excluded.payload_json
                """,
                (ckpt.thread_id, ckpt.approval_id, payload),
            )
            conn.commit()

    def _load_db(self, *, thread_id: str | None = None, approval_id: str | None = None) -> GraphCheckpoint | None:
        if self._db_path is None or not self._db_path.exists():
            return None
        with sqlite3.connect(str(self._db_path)) as conn:
            if thread_id is not None:
                row = conn.execute(
                    "SELECT payload_json FROM graph_checkpoints WHERE thread_id = ?", (thread_id,)
                ).fetchone()
            elif approval_id is not None:
                row = conn.execute(
                    "SELECT payload_json FROM graph_checkpoints WHERE approval_id = ?", (approval_id,)
                ).fetchone()
            else:
                row = None
        if not row:
            return None
        data = json.loads(row[0])
        ckpt = GraphCheckpoint(**data)
        self._by_thread[ckpt.thread_id] = ckpt
        self._by_approval[ckpt.approval_id] = ckpt.thread_id
        return ckpt

    def save_interrupt(
        self,
        *,
        thread_id: str,
        approval_id: str,
        next_node: str,
        state: dict[str, Any],
        interrupt_payload: dict[str, Any],
    ) -> GraphCheckpoint:
        ckpt = GraphCheckpoint(
            thread_id=thread_id,
            approval_id=approval_id,
            next_node=next_node,
            state=copy.deepcopy(state),
            interrupt_payload=dict(interrupt_payload),
        )
        self._by_thread[thread_id] = ckpt
        self._by_approval[approval_id] = thread_id
        self._persist(ckpt)
        self.trace_store.log_audit_event(
            "langgraph_hitl_checkpoint_saved",
            {
                "thread_id": thread_id,
                "approval_id": approval_id,
                "next_node": next_node,
            },
        )
        return ckpt

    def get_by_thread(self, thread_id: str) -> GraphCheckpoint | None:
        return self._by_thread.get(thread_id) or self._load_db(thread_id=thread_id)

    def get_by_approval(self, approval_id: str) -> GraphCheckpoint | None:
        tid = self._by_approval.get(approval_id)
        if tid and tid in self._by_thread:
            return self._by_thread[tid]
        return self._load_db(approval_id=approval_id)

    async def verify_approval_for_resume(self, approval_id: str) -> HITLApprovalRecord:
        """Read authoritative approval record from TraceStore `approvals` table."""
        rec = await self.trace_store.aget_approval(approval_id)
        if rec is None:
            raise KeyError(f"Approval record '{approval_id}' not found in approvals table.")
        if rec.status == "pending":
            raise PermissionError(
                f"Cannot resume thread: approval '{approval_id}' is still pending human decision."
            )
        return rec

    def mark_resumed(self, thread_id: str) -> None:
        ckpt = self.get_by_thread(thread_id)
        if ckpt is not None:
            ckpt.resumed = True
            self._persist(ckpt)
