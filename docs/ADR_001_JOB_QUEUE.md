# ADR-001: Durable Job Queue Architecture (PostgreSQL vs. Redis + ARQ)

- **Status:** Accepted (Phase 4 — Wave C, Item C1)
- **Date:** 2026-12-14
- **Context:** Phase 4 Wave C introduces durable background workers for Stage 2 asynchronous grading (`stage2_grade`), offline N=3 variance benchmarks (`benchmark_run`), and Six-Step Fixer optimization runs (`fixer_run`). Jobs must be idempotent, survive worker crashes mid-run without duplicate evaluations, carry zero PII (trace/run IDs only), support retry with backoff + a Dead-Letter Queue (DLQ), and expose a status API.

---

## Options Evaluated

### Option A: PostgreSQL-Backed Durable Queue (`SKIP LOCKED`) + SQLite Zero-Infra Parity *(Selected)*
Uses an `eval_jobs` table inside the PostgreSQL database already deployed in Wave B (`--profile pg`), with `SELECT ... FOR UPDATE SKIP LOCKED` for competing consumers, `UNIQUE (tenant_id, idempotency_key)` for deduplication, lease expiration (`lease_expires_at`) for crash recovery, and native SQL queries for status/DLQ inspection. A structurally identical `SQLiteJobQueue` (WAL + `BEGIN IMMEDIATE`) preserves the zero-infra local default.

| Criterion | Assessment |
| :--- | :--- |
| **Operational footprint** | **Lowest** — zero new stateful service; reuses Wave B PostgreSQL HA, backups, auth, and monitoring. |
| **Idempotency & exactly-once** | **Strong** — database-enforced `UNIQUE (tenant_id, idempotency_key)` on both `eval_jobs` and `evaluations` eliminates distributed lock races. |
| **Crash recovery** | **Deterministic** — expired `lease_expires_at` allows another worker to reclaim in-flight jobs automatically; paired with per-trial checkpoints, runs resume cleanly. |
| **DLQ & Status API** | **Trivial** — indexed SQL queries over `status`, `job_type`, `attempts`, `last_error`, and `result_summary` require no secondary result backend. |
| **Throughput ceiling** | ~500–2,000 jobs/sec — orders of magnitude above LLM-judge-bound evaluation workloads (typically 1–50 jobs/sec). |

### Option B: Redis + ARQ *(Deferred / Optional Future Adapter)*
Uses Redis as an in-memory broker/result store with `arq` async workers.

| Criterion | Assessment |
| :--- | :--- |
| **Operational footprint** | **Higher** — introduces a second stateful cluster (Redis AOF/RDB persistence, TLS, AUTH, memory eviction tuning). |
| **Idempotency & durability** | Requires custom Redis key TTL coordination; risk of eviction or split-brain between Redis job state and Postgres `evaluations` table. |
| **Throughput ceiling** | 10,000+ jobs/sec — beneficial only for sub-millisecond high-frequency jobs, not multi-second LLM judge calls. |

---

## Decision

1. **Adopt PostgreSQL (`PostgresJobQueue`) as the primary production durable `JobQueue` implementation**, backed by Alembic migration `0002_durable_jobs.py` (`SELECT ... FOR UPDATE SKIP LOCKED`, `UNIQUE (tenant_id, idempotency_key)`, lease recovery, exponential backoff, and DLQ).
2. **Ship `SQLiteJobQueue` as the zero-infra durable local default** sharing the exact same `DurableJobQueue` contract and passing the shared `verify_durable_job_queue_contract()` test kit alongside `PostgresJobQueue`.
3. **Keep `JobQueue` strictly behind a formal `typing.Protocol` contract** (`packages/eval_framework/contracts.py`) so any organization that later exceeds Postgres queue throughput (>2,000 jobs/sec) can plug in a Redis + ARQ adapter without changing `OnlineGateMiddleware`, `DurableWorker`, or `interface/api.py`.

---

## Consequences

- **Positive:** Teams deploying `--profile pg` get durable workers, idempotent grading, crash-resumable benchmarks, and a DLQ with **zero additional infrastructure** (no Redis required).
- **Positive:** Enforcing `UNIQUE (tenant_id, idempotency_key)` on both `eval_jobs` and `evaluations` guarantees that killing a worker mid-run cannot produce duplicate evaluations.
- **Trade-off:** Workers poll `eval_jobs` on a short configurable interval (e.g., 250–500ms, or `LISTEN/NOTIFY` later); this adds negligible latency compared to async Stage 2 LLM grading (500ms–3s).

---

## Rollback Plan

1. Drain active workers (`worker.stop()`) without dropping pending rows in `eval_jobs`.
2. Switch runtime execution back to in-process `asyncio` Stage 2 background tasks by setting `EVAL_DURABLE_WORKERS_ENABLED=false` (leaving zero impact on synchronous user requests).
3. If migrating to Redis + ARQ later, implement `DurableJobQueue` against Redis/ARQ behind `packages/eval_framework/contracts.py` and keep the SQLite/Postgres `eval_jobs` table read-only until drained.
