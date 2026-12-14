"""Checkpointer Wired to the TraceStore `approvals` Table for HITL Resume (Wave E — Item E1).

Persists graph thread state when `GatedToolNode` raises a HITL `interrupt()`, linking
`approval_id -> checkpoint` so once an authorized approver approves the halted action
in the HITL Inbox (`approvals` table), the graph resumes from its exact interrupted node
and executes the approved action exactly once with its deterministic idempotency key.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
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
    """Checkpointer wired directly to `TraceStore.approvals` for four-eyes HITL resume.

    Compatible with LangGraph's thread-keyed checkpointing model while verifying approval
    status directly against the authoritative `approvals` table before allowing resume.
    """

    def __init__(self, trace_store: TraceStore) -> None:
        self.trace_store = trace_store
        self._by_thread: dict[str, GraphCheckpoint] = {}
        self._by_approval: dict[str, str] = {}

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
        return self._by_thread.get(thread_id)

    def get_by_approval(self, approval_id: str) -> GraphCheckpoint | None:
        tid = self._by_approval.get(approval_id)
        return self._by_thread.get(tid) if tid else None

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
        ckpt = self._by_thread.get(thread_id)
        if ckpt is not None:
            ckpt.resumed = True
