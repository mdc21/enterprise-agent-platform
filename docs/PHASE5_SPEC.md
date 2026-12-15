# Phase 5 Specification: Governed Improvement at Scale (Finalized v1.0)

> **Status:** Approved Blueprint (2026-12-15)  
> **Prerequisites Met:** Phase 3.5 & Phase 4 exit criteria verified (`319 passed` offline, `221/221` acceptance IDs, `make test-local-docker` `4/4` live PostgreSQL + OTel integration passed, `[M]` sign-offs recorded in [CLAIMS_REGISTER.md](CLAIMS_REGISTER.md)).

---

## 1. Purpose & Capability Ladder (`L0 -> L4`)

Phases 1–4 built a platform that gates, evaluates, benchmarks, and repairs agents it hosts or wraps. Phase 5 extends that reliability & governance plane to **external agents** (via OpenTelemetry ingress), **root-cause fault attribution**, **multi-candidate Fixer search**, **progressive canary delivery with <=60s auto-rollback**, **multi-turn simulation**, **signed audit evidence packs**, and **multi-tenant Kubernetes/Helm operations**.

| Level | Name | Customer Provides | Platform Provides |
|---|---|---|---|
| **L0** | Ingest | Traces only (OTLP HTTP/protobuf or exported files) | Tenant API-key auth, ingress PII redaction, durable storage, fidelity report |
| **L1** | Evaluate | Verifier specs | Async grading, `not_evaluatable` artifact guard, calibration, regression queue, Fault Attribution (`WS2`) |
| **L2** | Propose | Bundle files in a repository | Tiered (`0..3`) Fixer v2 pull requests with evidence (`unverified`, never auto-merged) |
| **L3** | Verify | Environment adapter + datasets (`60/20/20`) | Guard-checked search, statistical gate promotion, signed evidence packs (`WS6`) |
| **L4** | Deploy | Routing integration (library, sidecar, or gateway) | Shadow dry-run, sequential canary (`1%->5%->25%->100%`), <=60s auto-rollback, 14-day holdback (`WS4`) |

---

## 2. Settled Phase 5 Decisions (No Open Ambiguities)

| Area | Settled Choice | Implementation Impact |
|---|---|---|
| **5a Corpus Strategy** | **Synthetic golden trace corpora + OTLP fixtures first**; Step 2 evaluates sanitized public OTel agent datasets (e.g., `Exgentic/agent-llm-traces`) under synthetic/public validation notes until `>= 2` design partners supply `200` real labeled failures (`Section 3`). | Sub-phase 5a exits cleanly with `DP1-synthetic`; live partner validation executes via configuration once partner streams connect. |
| **4 Model Families** | Local Ollama (`ollama/llama3.1:8b`, `ollama/qwen2.5-coder:7b`) + `groq/...` + `gemini/...` across `generator`, `judge`, `attribution`, and `simulator`. | `ModelRoutingConfig` adds `attribution_model` and `simulator_model` with optional strict cross-provider enforcement (`R5.3`). |
| **Dataset Split (`R3.1`)** | **3-way `60 / 20 / 20` (`train` / `dev` / `test`)** by stable SHA-256 hash; `[5]`-attempt test budget before rotation. Expand RAG (~150 tasks) and CRM (~75 tasks) synthetic corpora so `test` stays at `>= 30` RAG / `>= 15` CRM tasks. | Updated `dataset_split.py` + `scripts/expand_phase5_datasets.py`; test split stays strictly isolated until final candidate selection. |
| **Fixer Strategies (`R3.3`)** | Abstract `ProposalStrategy` plugin interface + internal LLM Fixer & deterministic template strategies + concrete **DSPy** adapter (`[dspy]` optional extra, zero impact on core `eval_framework`). | Multiple strategies compete in inner `train+dev` loop and emit typed `PatchAction` lists gated by policy Tiers `0..3`. |
| **Evidence Signing (`R6.2`)** | `KeySigner` protocol with **Local Dev Signer (`Ed25519`) default**, plus config-driven adapters for **AWS KMS**, **GCP Cloud KMS**, and **HashiCorp Vault Transit**. | Platform stores key references, verifies offline with `verify-pack`, and swaps KMS backend via env/config. |
| **Clustering Embeddings** | **Local-hash / Ollama embeddings by default** on PII-redacted text (`Section 6`); hosted embedding API opt-in via `tenant.allow_hosted_embeddings`. | Deterministic clustering (`R3.2`) requires zero external network calls by default. |
| **Hosting & Tenancy (`R7.1–R7.2`)** | Both self-hosted & multi-tenant vendor-hosted supported via **PostgreSQL Row-Level Security (`RLS`)** (`0003+` Alembic migration) + **Helm chart** (`infra/helm/enterprise-agent-platform/`). | Every Postgres query executes inside a tenant-scoped session (`SET LOCAL app.current_tenant_id`), verified by negative cross-tenant tests. |
| **RPO / RTO (`R7.4`)** | **`RPO <= 15 minutes`**, **`RTO <= 1 hour`**. | Verified by automated Postgres PITR/dump backup + restore drill validating post-restore audit hash chain (`R7.4`). |
| **Capacity Targets (`R7.8`)** | Derived from [LOAD_BASELINE_PHASE4.md](LOAD_BASELINE_PHASE4.md): `50,000` traces/day baseline (`<= 15 ms` gate overhead at `C=1` p95, `>= 500 RPS` horizontal gate target after pooling `DurableOutboxSpool` connection reuse). | Outbox spool connection pooling fixes the Phase 4 `187 RPS` mutex bottleneck (`LOAD_BASELINE_PHASE4.md`). |

---

## 3. Workstreams & Sub-Phases

- **Step 0b — Foundation Refactor & Schema `v2.0`:** Outbox connection pooling, `schema_version = "2.0"` (`session_id`, `turn_index`, migration from `1.0`), `tenant_id` in `VerifiedPrincipal` + hashed API keys, `60/20/20` dataset split + expanded RAG/CRM datasets.
- **Sub-phase 5a (`WS1` Interop & `WS2` Fault Attribution → Gate `DP1`):**
  - `WS1 (R1.1–R1.10)`: Authenticated `POST /v1/traces` (OTLP HTTP/JSON + protobuf), `PIIRedactor` + tenant attribute allow-list at ingress, budgeted sampling, declarative YAML mapping profiles (`LangGraph`, `PydanticAI`, `CrewAI`, `Google ADK`, `OpenAI/GenAI SDK`), `domain_artifacts` lifting, `requires_artifacts` → `not_evaluatable`, fidelity & `L0..L4` capability report, trace-to-benchmark export, `agentctl ingest-traces` file import + source digest, sanitized public corpus check.
  - `WS2 (R2.1–R2.7)`: 8-class taxonomy (`INSTRUCTION`, `RETRIEVAL`, `TOOL`, `ENVIRONMENT`, `MODEL`, `JUDGE`, `SPEC`, `UNKNOWN`), 4-layer attribution waterfall (deterministic → counterfactual replay → isolated-family LLM classifier → human override), calibration unverified/disagreement confidence discount, routing exclusions (`ENVIRONMENT`/`JUDGE`/`SPEC` excluded from Fixer & agent reward), `[0.8]` per-class precision gate on `[200]` labeled failures, trace viewer & audit report integration.
- **Sub-phase 5b (`WS3` Fixer v2 → Gate `DP2`):**
  - Deterministic seeded failure clustering; `ProposalStrategy` interface (`LLMFixerStrategy`, `TemplateFixerStrategy`, optional `DSPyProposalStrategy`); bounded inner `train+dev` search with non-conflicting patch merge; guard-set regression check (`R3.5`); Blast-Radius Tiers `0..3` (`Tier 3` issues without code); `GitProvider` + GitHub PR generator (`fixer/<run_id>`); rejected-patch hash/embedding suppression; secret/injection/policy scanner; cost/latency Pareto reporting; replayable seeded manifest.
- **Sub-phase 5c (`WS4` Progressive Delivery & Auto-Rollback → Gate `DP3`):**
  - Signed sticky `RoutingPolicy` (`v1: 90, v2: 10`), freeze windows, single-active-deployment lock, global kill switch; three routing adapters (**in-process Python library first**, HTTP **sidecar**, **gateway plugin**) passing one conformance suite; `supports_dry_run` shadow mode; sequential canary (`1% -> 5% -> 25% -> 100%`) gated past `25%` for Tier 1+; `<= 60s` automated alias rollback; `1–5%` 14-day holdback; per-stage immutable evidence snapshots.
- **Sub-phase 5d (`WS5` Multi-Turn + `WS6` Evidence Packs + `WS7` Enterprise Ops → Gate `DP4`):**
  - `WS5 (R5.1–R5.9)`: `SessionRecord`, seeded scenarios, `UserSimulator` (scripted, rule-based, isolated-family & strict-provider LLM), `turn | session` verifier scopes, trajectory loop/redundant-tool/recovery checks, first-bad-turn attribution, simulator validity score, multi-turn reference agent (`agents/helpdesk_triage_agent`).
  - `WS6 (R6.1–R6.7)`: Content-addressed Audit Evidence Packs (digests, gate stats, calibration/approvals, attribution, deployment timeline, redactions, chain verification), KMS `KeySigner` (`LocalEd25519` default + AWS/GCP/Vault config adapters) + `agentctl verify-pack`, JSON + HTML/PDF output, customizable NIST AI RMF control mapping, zero-PII default (`raw` requires approval), optional replay kit, legal-hold flag.
  - `WS7 (R7.1–R7.8)`: Helm chart (`self-hosted` & `vendor-hosted`), Postgres RLS migration (`0003+`) + negative isolation tests, per-tenant quotas/credentials/data-residency, OIDC group-to-role + SCIM mapping, backup/restore drill (`RPO<=15m`, `RTO<=1h`), SBOM + image signing + vulnerability CI, `n-1` zero-downtime upgrade test, operator dashboards & Phase 5 load test verification.
