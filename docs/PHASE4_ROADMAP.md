# Phase 4 Roadmap: Enterprise Reliability, Governance & FinOps Plane

> **Prerequisite:** Complete **Phase 3.5 Security & Architecture Hardening** ([PHASE3_5_HARDENING.md](PHASE3_5_HARDENING.md)) before starting Phase 4 features.
> **Strategic Positioning:** Position `enterprise-agent-platform` not as another agent builder competing with LangGraph or Dify, but as the **On-Premises Reliability, Governance & Cost-Control Plane** that makes agents built on *any* framework production-ready, cost-bounded, auditable, and self-healing on Day 2.

---

## Market Drivers ("The Agentic Reliability Gap")

- **Cost Overruns (71%):** Running agents in production costs more than building them — demanding runtime budgets, runaway-loop circuit breakers, and transparent generator-vs-verifier FinOps attribution.
- **Day-2 Ops Failures (94%):** Teams hit silent drift, regressions, and unmonitored failures post-launch — demanding rolling drift alerts, live HITL approval queues, Human Calibration workbenches, and automated CI promotion gates.
- **Immature Governance (Only 21% mature):** Regulated enterprises need verified security, audit exports, and on-premises deployment with zero mandatory cloud egress.

---

## Prioritized Phase 4 Feature Plan

### P0 — Runtime Cost Control (FinOps) & Universal Drop-In Integration
1. **Runtime FinOps & Cost-Control Guardrails (`packages/eval_framework/cost_guard.py`)**
   - Per-trace, per-user, and daily spend/token caps configured in protected policy files (`max_cost_per_trace_usd`, `max_tokens_per_trace`, `daily_budget_usd`, `max_tool_calls_per_turn`).
   - Runaway-loop circuit breaker inside `OnlineGateMiddleware` returning a safe fallback and logging `budget_exceeded`.
   - Separate **Generator spend** vs. **Verifier/Judge spend** attribution via `GET /api/analytics/finops`.
2. **Drop-In Framework Connectors (`packages/eval_framework/integrations/` + `interface/api.py`)**
   - **Optional LangGraph Adapter (`pip install -e ".[langgraph]"`):** Wrap any LangGraph `StateGraph` / `ToolNode` with Hook 1 Pre-Action + Hook 2 Pre-Delivery + Stage 2 Async Grading while keeping `packages/eval_framework/` core dependency-free (teams choose default native Python `asyncio` + Pydantic v2 **or** LangGraph).
   - **Universal REST Governance Sidecar (`POST /api/govern/pre-action`, `POST /api/govern/pre-delivery`, `POST /api/govern/ingest-trace`):** Enables non-Python builders (Dify, n8n, TypeScript/Java/Go microservices) to use the same governance plane over HTTP.

### P1 — Day-2 Ops Governance & Self-Healing Operations
3. **Day-2 Ops Control Plane Upgrades (`interface/`)**
   - **Live HITL Approval Queue (`POST /api/hitl/{id}/decide`):** Authorized managers (verified via token identity) approve or reject halted Pre-Action requests with recorded rationale.
   - **Production Drift & SLA Monitor (`packages/eval_framework/drift_monitor.py` + `GET /api/analytics/drift`):** Rolling window monitoring of reward, fallback rate, timeout rate, p95 latency, and cost-per-task against baseline thresholds.
   - **Human Calibration Workbench & Version Diff Viewer UI:** In-browser scoring against `calibration_rubric.md` with live Judge-vs-Human MAE charts, plus side-by-side `vN` vs. candidate `audit_report.md` diff viewer.
4. **Full Offline Promotion CI Workflow (`.github/workflows/eval_gate.yml`)**
   - Extends Wave 0 Minimal CI to run offline $N=3$ validation promotion checks on `fixer/*` PRs and post `audit_report.md` summaries directly on PRs.

### P2 — Air-Gapped On-Premises & Compliance Packaging
5. **On-Premises Production Stack (`deploy/docker-compose.onprem.yml`)**
   - `PostgresTraceStore(TraceStore)` (PostgreSQL + JSONB) + Redis durable async worker queue + optional local Ollama profile for **100% air-gapped on-premises deployment**.
6. **Security & Compliance Hardening**
   - Prompt-injection / jailbreak & output PII-leak blocking verifiers.
   - **One-Click Compliance Audit Export (`GET /api/audit/export`):** Timestamped SOC2 / EU AI Act / Internal Risk report summarizing HITL decisions, PII redaction stats, cross-model judge calibration agreement, budget compliance, and version promotion lineage.

### P3 — Ecosystem Extensions (Later)
7. **3rd Environment Adapter Archetype:** `EphemeralSandboxAdapter` (Docker/Testcontainers seeded DB reset per trial for Code/Finance agents) and OpenTelemetry / Langfuse exporters.
