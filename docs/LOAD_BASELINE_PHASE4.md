# Phase 4 Load Baseline & Online Gate Overhead SLO Targets

- **Measured:** 2026-12-14 on Apple Silicon macOS (Python 3.10.13, single-process `asyncio`, local SSD)
- **Workload:** 100 requests per concurrency tier (`1, 10, 25, 50`) using deterministic zero-latency mock turns to isolate pure **OnlineGateMiddleware** overhead (Hook 1 `wrap_tools` policy/RBAC check + Hook 2 deterministic verifier + PII redaction + durable persistence + hash-chained audit logging).
- **Reproduce:**
  ```bash
  .venv/bin/python scripts/benchmark_gate_overhead.py
  ```

---

## Measured Concurrent Latency & Throughput Baseline

| Concurrency | Mode | Throughput (RPS) | p50 (ms) | p95 (ms) | p99 (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | `ungated` (in-memory baseline) | 69,120.4 | 0.006 | 0.007 | 0.013 |
| **1** | `gated_sqlite` (WAL + hash chain) | 111.6 | **8.85** | **10.20** | **11.09** |
| **1** | `gated_outbox` (local durable spool) | 158.8 | **6.23** | **7.14** | **7.40** |
| **10** | `ungated` | 65,885.2 | 0.008 | 0.009 | 0.012 |
| **10** | `gated_sqlite` | **614.9** | **14.01** | **22.90** | **55.51** |
| **10** | `gated_outbox` | 197.0 | 50.02 | 52.50 | 53.79 |
| **25** | `ungated` | 68,973.5 | 0.007 | 0.007 | 0.011 |
| **25** | `gated_sqlite` | 415.8 | 59.00 | 72.44 | 98.08 |
| **25** | `gated_outbox` | 172.7 | 136.66 | 152.64 | 154.07 |
| **50** | `ungated` | 56,260.1 | 0.009 | 0.010 | 0.014 |
| **50** | `gated_sqlite` | 422.6 | 111.95 | 138.66 | 153.06 |
| **50** | `gated_outbox` | 187.5 | 243.05 | 259.03 | 271.73 |

---

## Observations from Baseline

1. **Sub-10ms overhead at low concurrency:** Single-stream deterministic Hook 1 + Hook 2 + PII redaction + durable persistence adds `6.2–8.9 ms` (`< 1%` of a typical 1–2s LLM turn).
2. **High throughput at 10x concurrency:** `gated_sqlite` sustains `614.9 RPS` with `p95 = 22.9 ms` on a single laptop process.
3. **Outbox mutex contention at high concurrency:** `DurableOutboxSpool.enqueue()` currently opens a fresh SQLite connection per write under `self._lock`, capping single-process outbox throughput near `~190 RPS` (`p95 = 259 ms` at `C=50`). Reusing a pooled connection / group-commit buffer in Phase 5 will raise outbox throughput > 1,000 RPS.

---

## Derived SLO Targets (Set from Baseline)

| Metric | Target SLO (Single Worker Process) | Alert Threshold |
| :--- | :--- | :--- |
| Deterministic gate overhead (`C=1`, p95) | **<= 15 ms** | > 25 ms |
| Deterministic gate overhead (`C=10`, p95) | **<= 40 ms** | > 75 ms |
| Deterministic gate overhead (`C=50`, p95) | **<= 200 ms** (`gated_sqlite`) / **<= 350 ms** (`gated_outbox`) | > 400 ms |
| Blocking LLM fast-judge budget (Hook 2) | **<= 800 ms** (hard timeout, configured per bundle) | Degraded-assurance rate > 5% (5m) |
| Stage 2 async grading impact on user latency | **0 ms blocking** (runs off-path via durable `eval_jobs` queue) | Queue lag > 60s |
| Online availability during Postgres outage | **100% turn success** (via `OutboxTraceStore`) | `eval_outbox_dropped_total > 0` |
