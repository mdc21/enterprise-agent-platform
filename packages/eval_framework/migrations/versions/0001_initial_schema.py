"""Initial multi-tenant PostgresTraceStore schema with JSONB, hash-chained audit & optional pgvector.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-13
"""

from __future__ import annotations

import os

from alembic import op

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


POSTGRES_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS trace_revisions (
        tenant_id TEXT NOT NULL DEFAULT 'default',
        trace_id TEXT NOT NULL,
        revision INTEGER NOT NULL,
        timestamp TIMESTAMPTZ NOT NULL,
        agent_id TEXT NOT NULL,
        agent_version TEXT NOT NULL,
        environment TEXT NOT NULL,
        user_id TEXT NOT NULL DEFAULT 'anonymous',
        task_id TEXT,
        latency_ms DOUBLE PRECISION NOT NULL,
        cost_usd DOUBLE PRECISION NOT NULL,
        fallback_triggered BOOLEAN NOT NULL DEFAULT FALSE,
        hitl_escalated BOOLEAN NOT NULL DEFAULT FALSE,
        assurance_level TEXT NOT NULL DEFAULT 'full',
        payload_json JSONB NOT NULL,
        PRIMARY KEY (tenant_id, trace_id, revision)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_pg_trace_tenant_agent_ts ON trace_revisions (tenant_id, agent_id, agent_version, timestamp DESC)",
    "CREATE INDEX IF NOT EXISTS idx_pg_trace_tenant_user ON trace_revisions (tenant_id, user_id)",
    "CREATE INDEX IF NOT EXISTS idx_pg_trace_flags ON trace_revisions (tenant_id, fallback_triggered, hitl_escalated, assurance_level)",
    """
    CREATE TABLE IF NOT EXISTS evaluations (
        tenant_id TEXT NOT NULL DEFAULT 'default',
        eval_id TEXT NOT NULL,
        trace_id TEXT NOT NULL,
        timestamp TIMESTAMPTZ NOT NULL,
        agent_id TEXT NOT NULL,
        agent_version TEXT NOT NULL,
        stage TEXT NOT NULL,
        cumulative_reward DOUBLE PRECISION NOT NULL,
        passed_all_blocking BOOLEAN NOT NULL,
        assurance_level TEXT NOT NULL DEFAULT 'full',
        payload_json JSONB NOT NULL,
        PRIMARY KEY (tenant_id, eval_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_pg_evals_trace ON evaluations (tenant_id, trace_id, timestamp ASC)",
    "CREATE INDEX IF NOT EXISTS idx_pg_evals_reward ON evaluations (tenant_id, agent_id, agent_version, cumulative_reward)",
    """
    CREATE TABLE IF NOT EXISTS regression_queue (
        tenant_id TEXT NOT NULL DEFAULT 'default',
        candidate_id TEXT NOT NULL,
        trace_id TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL,
        agent_id TEXT NOT NULL,
        agent_version TEXT NOT NULL,
        cumulative_reward DOUBLE PRECISION NOT NULL,
        trigger_reason TEXT NOT NULL,
        review_status TEXT NOT NULL DEFAULT 'pending_review',
        promoted_to_suite BOOLEAN NOT NULL DEFAULT FALSE,
        payload_json JSONB NOT NULL,
        PRIMARY KEY (tenant_id, candidate_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_pg_reg_status ON regression_queue (tenant_id, promoted_to_suite, created_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS calibration_queue (
        tenant_id TEXT NOT NULL DEFAULT 'default',
        audit_id TEXT NOT NULL,
        trace_id TEXT NOT NULL,
        eval_id TEXT NOT NULL,
        sampled_at TIMESTAMPTZ NOT NULL,
        agent_version TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending',
        payload_json JSONB NOT NULL,
        PRIMARY KEY (tenant_id, audit_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS calibration_reviews (
        tenant_id TEXT NOT NULL DEFAULT 'default',
        review_id TEXT NOT NULL,
        audit_id TEXT NOT NULL,
        reviewer_id TEXT NOT NULL,
        reviewed_at TIMESTAMPTZ NOT NULL,
        payload_json JSONB NOT NULL,
        PRIMARY KEY (tenant_id, review_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_pg_cal_rev_audit ON calibration_reviews (tenant_id, audit_id)",
    """
    CREATE TABLE IF NOT EXISTS approvals (
        tenant_id TEXT NOT NULL DEFAULT 'default',
        approval_id TEXT NOT NULL,
        trace_id TEXT NOT NULL,
        agent_id TEXT NOT NULL,
        agent_version TEXT NOT NULL,
        requester_id TEXT NOT NULL,
        tool_name TEXT NOT NULL,
        idempotency_key TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending',
        created_at TIMESTAMPTZ NOT NULL,
        decided_at TIMESTAMPTZ,
        decided_by TEXT,
        executed_at TIMESTAMPTZ,
        payload_json JSONB NOT NULL,
        PRIMARY KEY (tenant_id, approval_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_pg_approvals_status ON approvals (tenant_id, status, created_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS aa_calibrations (
        tenant_id TEXT NOT NULL DEFAULT 'default',
        calibration_key TEXT NOT NULL,
        agent_id TEXT NOT NULL,
        evaluator_digest TEXT NOT NULL,
        judge_model TEXT NOT NULL,
        noise_floor DOUBLE PRECISION NOT NULL,
        created_at TIMESTAMPTZ NOT NULL,
        payload_json JSONB NOT NULL,
        PRIMARY KEY (tenant_id, calibration_key)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_events (
        tenant_id TEXT NOT NULL DEFAULT 'default',
        seq BIGINT NOT NULL,
        timestamp TIMESTAMPTZ NOT NULL,
        event_type TEXT NOT NULL,
        payload_json JSONB NOT NULL,
        payload_digest TEXT NOT NULL,
        prev_hash TEXT NOT NULL,
        hash TEXT NOT NULL,
        PRIMARY KEY (tenant_id, seq)
    )
    """,
    """
    CREATE OR REPLACE FUNCTION eval_forbid_audit_mutation()
    RETURNS TRIGGER AS $$
    BEGIN
        RAISE EXCEPTION 'audit_events is append-only; UPDATE and DELETE are forbidden';
    END;
    $$ LANGUAGE plpgsql
    """,
    "DROP TRIGGER IF EXISTS trg_pg_audit_events_immutable ON audit_events",
    """
    CREATE TRIGGER trg_pg_audit_events_immutable
    BEFORE UPDATE OR DELETE ON audit_events
    FOR EACH ROW EXECUTE FUNCTION eval_forbid_audit_mutation()
    """,
    "REVOKE UPDATE, DELETE ON audit_events FROM PUBLIC",
)


def upgrade() -> None:
    for stmt in POSTGRES_SCHEMA_STATEMENTS:
        op.execute(stmt)

    # Optional pgvector support — strictly OFF by default (Wave B1)
    if os.getenv("EVAL_ENABLE_PGVECTOR", "false").lower() == "true":
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")
        op.execute(
            "ALTER TABLE trace_revisions ADD COLUMN IF NOT EXISTS input_embedding vector(768)"
        )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_pg_audit_events_immutable ON audit_events")
    op.execute("DROP FUNCTION IF EXISTS eval_forbid_audit_mutation()")
    for tbl in (
        "audit_events",
        "aa_calibrations",
        "approvals",
        "calibration_reviews",
        "calibration_queue",
        "regression_queue",
        "evaluations",
        "trace_revisions",
    ):
        op.execute(f"DROP TABLE IF EXISTS {tbl}")
