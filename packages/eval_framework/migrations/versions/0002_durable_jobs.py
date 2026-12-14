"""Add durable eval_jobs queue table and idempotency_key unique constraint on evaluations.

Revision ID: 0002_durable_jobs
Revises: 0001_initial_schema
Create Date: 2026-12-14
"""

from __future__ import annotations

from alembic import op

revision = "0002_durable_jobs"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


POSTGRES_JOBS_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS eval_jobs (
        tenant_id TEXT NOT NULL DEFAULT 'default',
        job_id TEXT NOT NULL,
        job_type TEXT NOT NULL,
        ref_id TEXT NOT NULL,
        idempotency_key TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'queued',
        attempts INTEGER NOT NULL DEFAULT 0,
        max_attempts INTEGER NOT NULL DEFAULT 3,
        next_run_at TIMESTAMPTZ NOT NULL,
        lease_expires_at TIMESTAMPTZ,
        worker_id TEXT,
        metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
        checkpoint_path TEXT,
        result_summary_json JSONB,
        last_error TEXT NOT NULL DEFAULT '',
        created_at TIMESTAMPTZ NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL,
        PRIMARY KEY (tenant_id, job_id),
        CONSTRAINT uq_eval_jobs_tenant_idem UNIQUE (tenant_id, idempotency_key)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_pg_jobs_claim ON eval_jobs (tenant_id, status, next_run_at ASC)",
    "CREATE INDEX IF NOT EXISTS idx_pg_jobs_lease ON eval_jobs (tenant_id, status, lease_expires_at ASC)",
    "ALTER TABLE evaluations ADD COLUMN IF NOT EXISTS idempotency_key TEXT",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_pg_evals_tenant_idem ON evaluations (tenant_id, idempotency_key) WHERE idempotency_key IS NOT NULL",
)


def upgrade() -> None:
    for stmt in POSTGRES_JOBS_SCHEMA_STATEMENTS:
        op.execute(stmt)


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS uq_pg_evals_tenant_idem")
    op.execute("ALTER TABLE evaluations DROP COLUMN IF EXISTS idempotency_key")
    op.execute("DROP TABLE IF EXISTS eval_jobs")
