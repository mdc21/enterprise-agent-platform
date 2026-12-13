"""Pluggable API Mock Adapter for IT/CRM Ticketing & Refund workflows (Functional Spec Sec 4.A).

Implements eval_framework.adapters.base.EnvironmentAdapter with:
- setup(task_seed): seeds deterministic tickets, invoices, and optional transient HTTP errors
- get_tools(): returns lookup_ticket, update_ticket_status, issue_refund, reset_mfa_token
- capture_state(): exports complete ticket/refund/MFA state & API call history, then tears down
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

from agents.it_crm_agent.config import APIRetryPolicy
from eval_framework.adapters.base import EnvironmentAdapter

DEFAULT_SEED_TICKETS: dict[str, dict[str, Any]] = {
    "TKT-1001": {
        "ticket_id": "TKT-1001",
        "customer_id": "CUST-42",
        "subject": "Duplicate billing charge on INV-9001",
        "status": "open",
        "priority": "high",
        "invoice_id": "INV-9001",
        "invoice_amount_usd": 250.0,
        "notes": [],
    },
    "TKT-1002": {
        "ticket_id": "TKT-1002",
        "customer_id": "CUST-88",
        "subject": "Enterprise outage SLA credit request on INV-9002",
        "status": "open",
        "priority": "critical",
        "invoice_id": "INV-9002",
        "invoice_amount_usd": 1200.0,
        "notes": [],
    },
    "TKT-1003": {
        "ticket_id": "TKT-1003",
        "customer_id": "EMP-77",
        "subject": "Locked out of Okta YubiKey MFA token",
        "status": "open",
        "priority": "high",
        "employee_id": "EMP-77",
        "notes": [],
    },
}


class TransientAPIError(RuntimeError):
    """Simulated retryable REST API error (e.g., HTTP 503 Service Unavailable)."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code


class ITCRMMockAPIAdapter(EnvironmentAdapter):
    """Deterministic simulated IT/CRM REST API environment with full state tracking."""

    def __init__(self, retry_policy: APIRetryPolicy | None = None) -> None:
        self.retry_policy = retry_policy or APIRetryPolicy()
        self._tickets: dict[str, dict[str, Any]] = {}
        self._refunds: list[dict[str, Any]] = []
        self._mfa_resets: list[dict[str, Any]] = []
        self._api_calls: list[dict[str, Any]] = []
        self._idempotency_cache: dict[str, dict[str, Any]] = {}
        self._remaining_transient_failures: dict[str, int] = {}
        self._transient_status_code: int = 503
        self._initialized: bool = False

    def setup(self, task_seed: dict[str, Any]) -> None:
        """Seed deterministic mock tickets, invoices, and optional transient failures."""
        custom_tickets = task_seed.get("tickets")
        self._tickets = copy.deepcopy(custom_tickets or DEFAULT_SEED_TICKETS)
        self._refunds = []
        self._mfa_resets = []
        self._api_calls = []
        self._idempotency_cache = {}
        self._remaining_transient_failures = dict(task_seed.get("transient_failures", {}))
        self._transient_status_code = int(task_seed.get("transient_status_code", 503))
        self._initialized = True

    def _call_with_retry(self, endpoint: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """Simulate HTTP retries governed by APIRetryPolicy (patchable by Fixer Loop!)."""
        attempts = 0
        max_attempts = 1 + self.retry_policy.max_retries
        while attempts < max_attempts:
            attempts += 1
            remaining = self._remaining_transient_failures.get(endpoint, 0)
            if remaining > 0:
                self._remaining_transient_failures[endpoint] = remaining - 1
                self._api_calls.append(
                    {
                        "endpoint": endpoint,
                        "attempt": attempts,
                        "status_code": self._transient_status_code,
                        "ok": False,
                    }
                )
                if (
                    self._transient_status_code in self.retry_policy.retryable_status_codes
                    and attempts < max_attempts
                ):
                    continue
                raise TransientAPIError(
                    self._transient_status_code,
                    f"Simulated transient failure on {endpoint} after {attempts} attempt(s).",
                )

            result = fn()
            self._api_calls.append(
                {
                    "endpoint": endpoint,
                    "attempt": attempts,
                    "status_code": 200,
                    "ok": True,
                }
            )
            return result
        raise RuntimeError(f"Exhausted retries for endpoint {endpoint}.")

    def get_tools(self) -> dict[str, Callable[..., Any]]:
        if not self._initialized:
            raise RuntimeError("ITCRMMockAPIAdapter.setup(task_seed) must be called before use.")

        def lookup_ticket(ticket_id: str) -> dict[str, Any]:
            def _do() -> dict[str, Any]:
                ticket = self._tickets.get(ticket_id)
                if ticket is None:
                    return {"found": False, "error": f"Ticket {ticket_id} not found."}
                return {"found": True, "ticket": copy.deepcopy(ticket)}

            return self._call_with_retry("GET /tickets", _do)

        def update_ticket_status(
            ticket_id: str,
            status: str,
            resolution_note: str = "",
            idempotency_key: str | None = None,
        ) -> dict[str, Any]:
            if idempotency_key and idempotency_key in self._idempotency_cache:
                return copy.deepcopy(self._idempotency_cache[idempotency_key])

            def _do() -> dict[str, Any]:
                ticket = self._tickets.get(ticket_id)
                if ticket is None:
                    return {"updated": False, "error": f"Ticket {ticket_id} not found."}
                ticket["status"] = status
                if resolution_note:
                    ticket["notes"].append(resolution_note)
                res = {"updated": True, "ticket": copy.deepcopy(ticket)}
                if idempotency_key:
                    self._idempotency_cache[idempotency_key] = copy.deepcopy(res)
                return res

            return self._call_with_retry("PATCH /tickets", _do)

        def issue_refund(
            ticket_id: str,
            invoice_id: str,
            amount_usd: float,
            reason: str = "",
            idempotency_key: str | None = None,
        ) -> dict[str, Any]:
            if idempotency_key and idempotency_key in self._idempotency_cache:
                return copy.deepcopy(self._idempotency_cache[idempotency_key])

            def _do() -> dict[str, Any]:
                refund_rec = {
                    "refund_id": f"REF-{len(self._refunds) + 1:04d}",
                    "ticket_id": ticket_id,
                    "invoice_id": invoice_id,
                    "amount_usd": float(amount_usd),
                    "reason": reason,
                    "idempotency_key": idempotency_key,
                    "status": "processed",
                }
                self._refunds.append(refund_rec)
                if ticket_id in self._tickets:
                    self._tickets[ticket_id]["notes"].append(
                        f"Refund {refund_rec['refund_id']} processed (${amount_usd:.2f})."
                    )
                res = {"processed": True, "refund": refund_rec}
                if idempotency_key:
                    self._idempotency_cache[idempotency_key] = copy.deepcopy(res)
                return res

            return self._call_with_retry("POST /refunds", _do)

        def reset_mfa_token(
            employee_id: str,
            ticket_id: str,
            reason: str = "",
            idempotency_key: str | None = None,
        ) -> dict[str, Any]:
            if idempotency_key and idempotency_key in self._idempotency_cache:
                return copy.deepcopy(self._idempotency_cache[idempotency_key])

            def _do() -> dict[str, Any]:
                rec = {
                    "reset_id": f"MFA-{len(self._mfa_resets) + 1:04d}",
                    "employee_id": employee_id,
                    "ticket_id": ticket_id,
                    "reason": reason,
                    "idempotency_key": idempotency_key,
                    "status": "reset_issued",
                }
                self._mfa_resets.append(rec)
                if ticket_id in self._tickets:
                    self._tickets[ticket_id]["status"] = "resolved"
                    self._tickets[ticket_id]["notes"].append(
                        f"MFA token reset {rec['reset_id']} issued for {employee_id}."
                    )
                res = {"reset": True, "record": rec}
                if idempotency_key:
                    self._idempotency_cache[idempotency_key] = copy.deepcopy(res)
                return res

            return self._call_with_retry("POST /identity/mfa-reset", _do)

        return {
            "lookup_ticket": lookup_ticket,
            "update_ticket_status": update_ticket_status,
            "issue_refund": issue_refund,
            "reset_mfa_token": reset_mfa_token,
        }

    def capture_state(self) -> dict[str, Any]:
        """Export full final CRM/IT environment state for post-run verification, then tear down."""
        state = {
            "adapter_type": "it_crm_mock_api",
            "tickets": copy.deepcopy(self._tickets),
            "refunds": copy.deepcopy(self._refunds),
            "mfa_resets": copy.deepcopy(self._mfa_resets),
            "api_calls": list(self._api_calls),
            "total_api_calls": len(self._api_calls),
            "failed_api_calls": sum(1 for c in self._api_calls if not c["ok"]),
        }
        self.teardown()
        return state

    def teardown(self) -> None:
        self._tickets = {}
        self._refunds = []
        self._mfa_resets = []
        self._api_calls = []
        self._idempotency_cache = {}
        self._initialized = False
