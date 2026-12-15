"""Phase 5 Multi-Tenant RLS, Sessions, Attributions, Deployments & Evidence Packs.

Revision ID: 0003_phase5_multitenant_rls_sessions
Revises: 0002_durable_jobs
Create Date: 2026-12-15
"""

from __future__ import annotations

from alembic import op

revision = "0003_phase5_multitenant_rls"
down_revision = "0002_durable_jobs"
branch_labels = None
depends_on = None

RLS_TABLES: tuple[str, ...] = (
    "trace_revisions",
    "evaluations",
    "regression_queue",
    "calibration_queue",
    "calibration_reviews",
    "approvals",
    "aa_calibrations",
    "audit_events",
    "eval_jobs",
    "sessions",
    "attributions",
    "deployments",
    "api_keys",
    "evidence_packs",
)

PHASE5_DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS sessions (
        tenant_id TEXT NOT NULL DEFAULT 'default',
        session_id TEXT NOT NULL,
        agent_id TEXT NOT NULL,
        agent_version TEXT NOT NULL,
        outcome TEXT NOT NULL,
        goal_completed BOOLEAN NOT NULL DEFAULT FALSE,
        session_reward DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        created_at TIMESTAMPTZ NOT NULL,
        payload_json JSONB NOT NULL,
        PRIMARY KEY (tenant_id, session_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS attributions (
        tenant_id TEXT NOT NULL DEFAULT 'default',
        trace_id TEXT NOT NULL,
        primary_cause TEXT NOT NULL,
        confidence DOUBLE PRECISION NOT NULL,
        excluded_from_fixer BOOLEAN NOT NULL DEFAULT FALSE,
        excluded_from_reward BOOLEAN NOT NULL DEFAULT FALSE,
        created_at TIMESTAMPTZ NOT NULL,
        payload_json JSONB NOT NULL,
        PRIMARY KEY (tenant_id, trace_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS deployments (
        tenant_id TEXT NOT NULL DEFAULT 'default',
        deployment_id TEXT NOT NULL,
        agent_id TEXT NOT NULL,
        state TEXT NOT NULL,
        strategy TEXT NOT NULL,
        tier INTEGER NOT NULL,
        created_at TIMESTAMPTZ NOT NULL,
        payload_json JSONB NOT NULL,
        PRIMARY KEY (tenant_id, deployment_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS api_keys (
        tenant_id TEXT NOT NULL DEFAULT 'default',
        key_id TEXT NOT NULL,
        key_hash TEXT NOT NULL,
        revoked BOOLEAN NOT NULL DEFAULT FALSE,
        created_at TIMESTAMPTZ NOT NULL,
        payload_json JSONB NOT NULL,
        PRIMARY KEY (tenant_id, key_id),
        CONSTRAINT uq_api_keys_hash UNIQUE (key_hash)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS evidence_packs (
        tenant_id TEXT NOT NULL DEFAULT 'default',
        pack_id TEXT NOT NULL,
        agent_id TEXT NOT NULL,
        agent_version TEXT NOT NULL,
        content_digest TEXT NOT NULL,
        legal_hold BOOLEAN NOT NULL DEFAULT FALSE,
        generated_at TIMESTAMPTZ NOT NULL,
        payload_json JSONB NOT NULL,
        PRIMARY KEY (tenant_id, pack_id)
    )
    """,
)


def upgrade() -> None:
    for stmt in PHASE5_DDL_STATEMENTS:
        op.execute(stmt)
    for tbl in RLS_TABLES:
        op.execute(f"ALTER TABLE {tbl} ENABLE ROW LEVEL SECURITY")
        op.execute(f"DROP POLICY IF EXISTS p_tenant_isolation ON {tbl}")
        op.execute(
            f"CREATE POLICY p_tenant_isolation ON {tbl} "
            f"USING (tenant_id = COALESCE(NULLIF(current_setting('app.current_tenant_id', true), ''), 'default')) "
            f"WITH CHECK (tenant_id = COALESCE(NULLIF(current_setting('app.current_tenant_id', true), ''), 'default'))"
        )


def downgrade() -> None:
    for tbl in reversed(RLS_TABLES):
        op.execute(f"DROP POLICY IF EXISTS p_tenant_isolation ON {tbl}")
        op.execute(f"ALTER TABLE {tbl} DISABLE ROW LEVEL SECURITY")
    for tbl in ("evidence_packs", "api_keys", "deployments", "attributions", "sessions"):
        op.execute(f"DROP TABLE IF EXISTS {tbl}")
