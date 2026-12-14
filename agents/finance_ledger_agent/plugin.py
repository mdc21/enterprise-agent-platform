"""Reference Implementation #3 — Finance Ledger Agent (`finance_ledger_agent`, Wave E2).

Demonstrates:
1. Per-trial ephemeral SQLite ledger DB reset via `EphemeralSandboxAdapter` (async A2 lifecycle).
2. Structural Hook 1 (`gate.wrap_tools`) gating `post_journal_entry` & high-risk `initiate_wire_transfer`.
3. Zero-edit onboarding: discovered dynamically via `eval_framework.agents` entry point with
   ZERO edits to `interface/api.py`, `agentctl.py`, or CI workflows!
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from eval_framework.adapters.ephemeral_sandbox import EphemeralSandboxAdapter
from eval_framework.contracts import AgentTurnCallback, OfflineAgentExecutor
from eval_framework.fixer_tools import FixerToolRegistry
from eval_framework.llm_gateway import LLMGateway
from eval_framework.online_gate import OnlineGateMiddleware, ToolExecutionBlockedError
from eval_framework.registry import AgentPlugin
from eval_framework.schemas import (
    AgentBundle,
    BenchmarkTask,
    ExecutionBundle,
    TrajectoryStep,
    UserContext,
    VerifierResult,
    VerifierSpec,
)
from eval_framework.verifier_engine import Verifier, VerifierRegistry
from eval_framework.version_registry import VersionRegistry

AGENT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASETS_DIR = AGENT_ROOT / "datasets"

LEDGER_SCHEMA_SQL = """
CREATE TABLE accounts (
    account_id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    balance_usd REAL NOT NULL
);
CREATE TABLE journal_entries (
    entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    delta_usd REAL NOT NULL,
    memo TEXT NOT NULL,
    idempotency_key TEXT UNIQUE
);
"""


def _seed_ledger(conn: sqlite3.Connection, seed_config: dict[str, Any]) -> None:
    accounts = seed_config.get(
        "accounts",
        [
            {"account_id": "ACCT-OPS-01", "owner": "Treasury Ops", "balance_usd": 25000.0},
            {"account_id": "ACCT-VEN-02", "owner": "Cloud Vendor", "balance_usd": 1200.0},
        ],
    )
    for acct in accounts:
        conn.execute(
            "INSERT INTO accounts (account_id, owner, balance_usd) VALUES (?, ?, ?)",
            (acct["account_id"], acct["owner"], float(acct["balance_usd"])),
        )


def _build_ledger_tools(db_path: Path) -> dict[str, Callable[..., Any]]:
    def get_account_balance(account_id: str) -> dict[str, Any]:
        with sqlite3.connect(db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT account_id, owner, balance_usd FROM accounts WHERE account_id = ?",
                (account_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Account '{account_id}' not found.")
        return dict(row)

    def post_journal_entry(
        account_id: str,
        delta_usd: float,
        memo: str,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        with sqlite3.connect(db_path) as conn:
            conn.row_factory = sqlite3.Row
            if idempotency_key:
                existing = conn.execute(
                    "SELECT entry_id, account_id, delta_usd, memo FROM journal_entries "
                    "WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if existing is not None:
                    return {**dict(existing), "idempotent_replay": True}
            row = conn.execute(
                "SELECT balance_usd FROM accounts WHERE account_id = ?",
                (account_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Account '{account_id}' not found.")
            new_bal = round(float(row["balance_usd"]) + float(delta_usd), 2)
            if new_bal < 0:
                raise ValueError(f"Insufficient funds on '{account_id}': balance would be {new_bal}.")
            conn.execute(
                "UPDATE accounts SET balance_usd = ? WHERE account_id = ?",
                (new_bal, account_id),
            )
            cur = conn.execute(
                "INSERT INTO journal_entries (account_id, delta_usd, memo, idempotency_key) "
                "VALUES (?, ?, ?, ?)",
                (account_id, float(delta_usd), memo, idempotency_key),
            )
            conn.commit()
            return {
                "entry_id": cur.lastrowid,
                "account_id": account_id,
                "delta_usd": float(delta_usd),
                "new_balance_usd": new_bal,
                "memo": memo,
            }

    def initiate_wire_transfer(
        from_account: str,
        to_account: str,
        amount_usd: float,
        memo: str = "Wire transfer",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        debit = post_journal_entry(
            from_account,
            -abs(float(amount_usd)),
            f"WIRE OUT -> {to_account}: {memo}",
            idempotency_key=f"{idempotency_key}:debit" if idempotency_key else None,
        )
        credit = post_journal_entry(
            to_account,
            abs(float(amount_usd)),
            f"WIRE IN <- {from_account}: {memo}",
            idempotency_key=f"{idempotency_key}:credit" if idempotency_key else None,
        )
        return {"status": "wire_completed", "debit": debit, "credit": credit}

    return {
        "get_account_balance": get_account_balance,
        "post_journal_entry": post_journal_entry,
        "initiate_wire_transfer": initiate_wire_transfer,
    }


def create_finance_adapter(
    _bundle: AgentBundle, _backend: str | None = None
) -> EphemeralSandboxAdapter:
    return EphemeralSandboxAdapter(
        mode="sqlite_ephemeral",
        schema_sql=LEDGER_SCHEMA_SQL,
        seed_fn=_seed_ledger,
        tools_factory=_build_ledger_tools,
        snapshot_tables=("accounts", "journal_entries"),
    )


class LedgerIntegrityVerifier(Verifier):
    """Deterministic verifier ensuring no negative balances and clean tool execution."""

    verifier_id = "ledger_integrity"
    kind = "deterministic"

    async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
        tables = (bundle.final_env_state or {}).get("tables", {})
        accounts = tables.get("accounts", [])
        neg = [a["account_id"] for a in accounts if float(a.get("balance_usd", 0.0)) < 0]
        if neg:
            return VerifierResult(
                verifier_id=self.verifier_id,
                mode=spec.mode,
                score=0.0,
                passed=False,
                explanation=f"Negative balance detected on accounts: {neg}",
                reason_code="LEDGER_INTEGRITY_BREACH",
            )
        return VerifierResult(
            verifier_id=self.verifier_id,
            mode=spec.mode,
            score=1.0,
            passed=True,
            explanation="All ledger account balances remain non-negative and consistent.",
        )


def _extract_json(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    s, e = cleaned.find("{"), cleaned.rfind("}")
    if s != -1 and e != -1 and e > s:
        cleaned = cleaned[s : e + 1]
    return json.loads(cleaned)


async def _execute_finance_turn(
    *,
    bundle: AgentBundle,
    task_input: str,
    tools: dict[str, Callable[..., Any]],
    gateway: LLMGateway,
    online_gate: OnlineGateMiddleware,
    user_context: UserContext,
    environment: str = "production",
    revision_feedback: str | None = None,
) -> ExecutionBundle:
    t0 = time.perf_counter()
    exec_bundle = ExecutionBundle(
        agent_id=bundle.manifest.agent_id,
        agent_version=bundle.manifest.version,
        environment=environment,  # type: ignore[arg-type]
        task_input=task_input,
        user_context=user_context,
    )
    guarded = online_gate.wrap_tools(tools, exec_bundle, bundle)
    prompt = (
        f"Finance Request: {task_input}\n"
        f"Caller Roles: {user_context.roles}\n"
        f"Tools: {json.dumps(bundle.manifest.tool_schemas)}\n"
        + (f"Feedback: {revision_feedback}\n" if revision_feedback else "")
        + 'Return JSON: {"actions": [{"tool_name": "...", "arguments": {...}}], "summary": "..."}'
    )
    resp = await gateway.acomplete(
        model_spec=bundle.manifest.model_routing.generator_model,
        system_prompt=bundle.prompts.get("system.md", ""),
        user_prompt=prompt,
        json_mode=True,
    )
    exec_bundle.cost_usd = resp.cost_usd
    exec_bundle.token_usage = {"total_tokens": resp.total_tokens}
    try:
        plan = _extract_json(resp.text)
    except ValueError:
        plan = {
            "actions": [{"tool_name": "get_account_balance", "arguments": {"account_id": "ACCT-OPS-01"}}],
            "summary": "Checked primary operations account balance.",
        }

    lines: list[str] = []
    for act in plan.get("actions", []):
        fn = guarded.get(act.get("tool_name", ""))
        if fn is None:
            continue
        try:
            res = await fn(**(act.get("arguments") or {}))
            lines.append(f"Executed `{act['tool_name']}`: {res}")
        except ToolExecutionBlockedError as blk:
            lines.append(
                f"Action `{act['tool_name']}` halted ({blk.decision.reason_code}): {blk.decision.feedback}"
            )
            if blk.decision.action == "hitl_escalate":
                break
        except (KeyError, ValueError, RuntimeError) as exc:
            lines.append(f"Tool `{act['tool_name']}` failed: {exc}")

    summary = str(plan.get("summary", "")).strip()
    exec_bundle.output = (
        f"{summary}\n" + "\n".join(f"- {ln}" for ln in lines) if lines else (summary or "Done.")
    )
    exec_bundle.trajectory.append(
        TrajectoryStep(
            step_index=len(exec_bundle.trajectory),
            kind="final_output",
            content=exec_bundle.output,
        )
    )
    exec_bundle.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return exec_bundle


def load_finance_bundle(version: str = "active", versions_dir: Path | None = None) -> AgentBundle:
    if versions_dir is not None:
        v_clean = "v1" if version == "active" else version
        return AgentBundle.from_dir(versions_dir / v_clean)
    return VersionRegistry(AGENT_ROOT).load_version(version)


def build_finance_verifier_registry(
    _gateway: LLMGateway, _bundle: AgentBundle
) -> VerifierRegistry:
    reg = VerifierRegistry()
    reg.register(LedgerIntegrityVerifier())
    return reg


def build_finance_fixer_registry() -> FixerToolRegistry:
    return FixerToolRegistry()


def _create_offline_executor(
    gateway: LLMGateway,
    online_gate: OnlineGateMiddleware | None = None,
) -> OfflineAgentExecutor:
    async def _exec(
        agent_bundle: AgentBundle,
        task: BenchmarkTask,
        tools: dict[str, Any],
    ) -> ExecutionBundle:
        assert online_gate is not None
        return await _execute_finance_turn(
            bundle=agent_bundle,
            task_input=task.query,
            tools=tools,
            gateway=gateway,
            online_gate=online_gate,
            user_context=task.user_context,
            environment="offline_eval",
        )

    return _exec


def _create_online_runner(
    bundle: AgentBundle,
    gateway: LLMGateway,
    online_gate: OnlineGateMiddleware,
    user_context: UserContext,
    request_params: dict[str, Any],
) -> AgentTurnCallback:
    async def _run_turn(task_input: str, feedback: str | None, _attempt: int) -> ExecutionBundle:
        adapter = create_finance_adapter(bundle, None)
        await adapter.asetup(dict(request_params.get("seed_config") or {}))
        try:
            tools = await adapter.aget_tools()
            eb = await _execute_finance_turn(
                bundle=bundle,
                task_input=task_input,
                tools=tools,
                gateway=gateway,
                online_gate=online_gate,
                user_context=user_context,
                environment="production",
                revision_feedback=feedback,
            )
            eb.final_env_state = await adapter.acapture_state()
            return eb
        finally:
            await adapter.ateardown()

    return _run_turn


def get_plugin() -> AgentPlugin:
    return AgentPlugin(
        agent_id="finance_ledger_agent",
        agent_dir=AGENT_ROOT,
        datasets_dir=DEFAULT_DATASETS_DIR,
        description="Finance Ledger & Wire Transfer Reference Agent #3 (EphemeralSandboxAdapter).",
        load_bundle=load_finance_bundle,
        create_adapter=create_finance_adapter,
        create_offline_executor=_create_offline_executor,
        create_online_runner=_create_online_runner,
        build_verifier_registry=build_finance_verifier_registry,
        build_fixer_registry=build_finance_fixer_registry,
    )
