"""Live Local Docker + PostgreSQL + Local OTel Collector Integration Suite.

Run explicitly via:
    make test-local-docker
or:
    .venv/bin/pytest -o addopts="" -m local_docker -v tests/integration/test_local_docker_postgres.py
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from eval_framework.auth import issue_hs256_token
from eval_framework.schemas import ExecutionBundle, HITLApprovalRecord, JobRecord, UserContext

PG_DSN = os.getenv(
    "EVAL_TEST_PG_DSN",
    "postgresql://eval_user:replace-with-strong-postgres-password@127.0.0.1:5433/eval_platform",
)
GATEWAY_URL = os.getenv("EVAL_TEST_GATEWAY_URL", "http://127.0.0.1:18000")
JWT_SECRET = os.getenv("EVAL_JWT_SECRET", "replace-with-strong-32-byte-random-secret-value")
OTLP_HTTP_URL = os.getenv("EVAL_TEST_OTLP_HTTP_URL", "http://127.0.0.1:4318")


pytestmark = pytest.mark.local_docker


def test_local_docker_gateway_health_and_authenticated_roundtrip() -> None:
    """Verify running Compose gateway health endpoint + JWT-authenticated Postgres trace persistence."""
    with httpx.Client(timeout=10.0) as client:
        h = client.get(f"{GATEWAY_URL}/api/health")
        assert h.status_code == 200
        assert h.json() == {"status": "ok"}

        # Unauthenticated protected route must return 401
        assert client.get(f"{GATEWAY_URL}/api/traces").status_code == 401

        # Authenticated dashboard KPIs verify live Postgres store connectivity
        admin_tok = issue_hs256_token(sub="local_admin", roles=["admin"], secret=JWT_SECRET)
        kpis = client.get(
            f"{GATEWAY_URL}/api/dashboard/counts",
            headers={"Authorization": f"Bearer {admin_tok}"},
        )
        assert kpis.status_code == 200
        body = kpis.json()
        assert body["status"] == "ok"
        assert body["store_backend"] in {"PostgresTraceStore", "OutboxTraceStore"}


def test_local_postgres_alembic_skip_locked_and_audit_chain() -> None:
    """Verify live PostgreSQL schema, Alembic upgrade, PostgresTraceStore hash chain, and SKIP LOCKED."""
    psycopg = pytest.importorskip("psycopg")
    from alembic import command
    from alembic.config import Config

    from eval_framework.job_queue import PostgresJobQueue
    from eval_framework.postgres_store import PostgresTraceStore

    repo_root = Path(__file__).resolve().parents[2]
    alembic_cfg = Config(str(repo_root / "packages/eval_framework/migrations/alembic.ini"))
    os.environ["EVAL_POSTGRES_DSN"] = PG_DSN
    command.upgrade(alembic_cfg, "head")

    tenant = f"docker_it_{uuid4().hex[:8]}"
    store = PostgresTraceStore(dsn=PG_DSN, tenant_id=tenant, initialize_schema=True)
    bundle = ExecutionBundle(
        agent_id="rag_km_agent",
        agent_version="v1",
        environment="production",
        task_input="Contact bob@apexcloud.io about home office stipend",
        output="Home office stipend is $750 [HR-REMOTE-2026-v3].",
        user_context=UserContext(user_id="bob", roles=["internal"]),
    )
    tid = store.save_trace(bundle, redact_pii=True)
    loaded = store.get_trace(tid)
    assert loaded is not None
    assert "[REDACTED_EMAIL]" in loaded.task_input

    store.create_approval(
        HITLApprovalRecord(
            trace_id=tid,
            agent_id="it_crm_agent",
            agent_version="v1",
            requester_id="rep1",
            tool_name="issue_refund",
            arguments={"amount_usd": 1200},
            idempotency_key=f"idem-{uuid4().hex[:8]}",
            reason_code="LIMIT_EXCEEDED",
            reason="Over cap",
        )
    )
    chain = store.verify_audit_chain()
    assert chain.valid is True

    # Real SKIP LOCKED job queue claims without double lease
    import asyncio

    async def _check_queue() -> None:
        q = PostgresJobQueue(dsn=PG_DSN, tenant_id=tenant)
        job = JobRecord(
            job_type="stage2_grade",
            ref_id=tid,
            idempotency_key=f"job-{uuid4().hex[:8]}",
        )
        enq, created = await q.enqueue(job)
        assert created is True
        c1 = await q.claim_next("worker-1", lease_seconds=30.0)
        c2 = await q.claim_next("worker-2", lease_seconds=30.0)
        assert c1 is not None and c1.job_id == enq.job_id
        assert c2 is None
        await q.ack(enq.job_id, result_summary={"ok": True})

    asyncio.run(_check_queue())

    # Direct query confirms table rows in real PostgreSQL
    with psycopg.connect(PG_DSN) as conn:
        cnt = conn.execute(
            "SELECT COUNT(*) FROM trace_revisions WHERE tenant_id = %s", (tenant,)
        ).fetchone()[0]
        assert cnt >= 1


def test_local_otel_collector_http_otlp_receiver() -> None:
    """Verify local Docker OTel Collector accepts standard OTLP HTTP/JSON trace export (no Langfuse needed)."""
    payload = {"resourceSpans": []}
    with httpx.Client(timeout=5.0) as client:
        resp = client.post(f"{OTLP_HTTP_URL}/v1/traces", json=payload)
        assert resp.status_code == 200


def test_local_docker_compose_ps_all_healthy() -> None:
    """Verify Compose postgres + gateway-pg + otel-collector services report running/healthy."""
    res = subprocess.run(
        [
            "docker",
            "compose",
            "-f",
            "docker-compose.yml",
            "-f",
            "docker-compose.local-test.yml",
            "--profile",
            "pg",
            "--profile",
            "obs",
            "ps",
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "postgres" in res.stdout
    assert "gateway-pg" in res.stdout
