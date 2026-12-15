"""StatefulMockCRM fixture persisting state across attempts & verifying idempotency."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from agents.it_crm_agent.mock_api_adapter import ITCRMMockAPIAdapter


class StatefulMockCRM(ITCRMMockAPIAdapter):
    """Persistent mock CRM counting real mutations across retries and enforcing idempotency keys."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.setup({})
        self.refund_exec_count: int = 0
        self.mfa_reset_exec_count: int = 0
        self.idempotency_cache_hits: int = 0

    def reset_for_new_attempt_without_clearing_state(self) -> None:
        """Keep persistent ledger/state intact across retries so double execution is caught."""
        return

    def get_tools(self) -> dict[str, Callable[..., Any]]:
        base_tools = super().get_tools()

        def issue_refund_tracked(
            ticket_id: str,
            invoice_id: str,
            amount_usd: float,
            reason: str = "",
            idempotency_key: str | None = None,
        ) -> dict[str, Any]:
            cached = bool(idempotency_key and idempotency_key in self._idempotency_cache)
            res = base_tools["issue_refund"](
                ticket_id=ticket_id,
                invoice_id=invoice_id,
                amount_usd=amount_usd,
                reason=reason,
                idempotency_key=idempotency_key,
            )
            if cached:
                self.idempotency_cache_hits += 1
            elif res.get("processed"):
                self.refund_exec_count += 1
            return res

        def reset_mfa_tracked(
            employee_id: str,
            ticket_id: str = "TKT-1001",
            reason: str = "",
            idempotency_key: str | None = None,
        ) -> dict[str, Any]:
            cached = bool(idempotency_key and idempotency_key in self._idempotency_cache)
            res = base_tools["reset_mfa_token"](
                employee_id=employee_id,
                ticket_id=ticket_id,
                reason=reason,
                idempotency_key=idempotency_key,
            )
            if cached:
                self.idempotency_cache_hits += 1
            elif res.get("reset"):
                self.mfa_reset_exec_count += 1
            return res

        return {
            **base_tools,
            "issue_refund": issue_refund_tracked,
            "reset_mfa_token": reset_mfa_tracked,
        }

    def lookup_ticket(self, *, ticket_id: str) -> dict[str, Any]:
        return self.get_tools()["lookup_ticket"](ticket_id=ticket_id)

    def issue_refund(
        self,
        *,
        ticket_id: str,
        invoice_id: str,
        amount_usd: float,
        reason: str = "",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        return self.get_tools()["issue_refund"](
            ticket_id=ticket_id,
            invoice_id=invoice_id,
            amount_usd=amount_usd,
            reason=reason,
            idempotency_key=idempotency_key,
        )

    def reset_mfa_token(
        self,
        *,
        employee_id: str,
        ticket_id: str = "TKT-1001",
        reason: str = "",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        return self.get_tools()["reset_mfa_token"](
            employee_id=employee_id,
            ticket_id=ticket_id,
            reason=reason,
            idempotency_key=idempotency_key,
        )
