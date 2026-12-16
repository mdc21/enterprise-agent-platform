# Enterprise Agent Platform — Interactive Development Process & Evolution Log

> **Scope:** Documents the end-to-end human-in-the-loop (HITL) engineering process used to design, build, harden, scale, and verify `enterprise-agent-platform` from initial concept to Phase 5 completion (`2026-12-12` to `2026-12-16`).  
> **Primary Evidence Sources:** Session transcript (`ddc0135e-8942-4cdd-b02b-21668e41fe49`), repository `git log` (`9e75ae6`..`c7da39f`), and project documentation under `docs/`.

---

## 1. Core Operating Model (Interactive Spec-Driven Loop)

Rather than generating code in a single open-ended pass, development followed a repeatable **6-step interactive governance loop** at every phase boundary:

```mermaid
flowchart LR
    U["1. User Intent / Spec Drop"] --> A["2. LLM Codebase Impact & Gap Audit"]
    A --> Q["3. Explicit Clarifications (No Assumptions)"]
    Q --> D["4. User Decisions & Tradeoff Sign-Off"]
    D --> I["5. Wave-Based Implementation + Tests"]
    I --> V["6. Live CLI / Docker Verification & Git Commit"]
    V --> U
```

### Key Process Rules Established Early
1. **"Ask, Don't Assume":** On every major phase handoff (Phase 2, Phase 3.5/4 acceptance plan, Phase 5 spec, Phase 5 acceptance test plan), the user explicitly instructed the LLM to review the specification against the existing codebase, surface conflicts or ambiguous placeholders, and ask before writing code.
2. **Auditability & Traceability First:** Every generated feature, spec claim, and acceptance test ID was required to map 1-to-1 to code and verification evidence (`CLAIMS_REGISTER.md`, `generate_acceptance_matrix.py`, `docs-lint`).
3. **Zero-Infra Local Default + Production Parity:** Local development stayed runnable out-of-the-box with SQLite, `local_hash` / Ollama, and in-process `asyncio`, while production backends (PostgreSQL, `pgvector`, OTLP, Helm, KMS) sat behind clean adapter interfaces.
4. **Pause-and-Document Checkpoints:** Whenever complexity jumped (after Phase 2/3, before Phase 3.5, after Phase 4, before Phase 5), the user paused implementation to align documentation (`FUNCTIONAL_SPEC.md`, `TECHNICAL_DESIGN.md`, `IMPLEMENTATION_SUMMARY.md`, `CLAIMS_REGISTER.md`) with reality in code.

---

## 2. Progressive Evolution Across Phases

| Phase | Dates (UTC) | Key Commits | What Changed & Why |
| :--- | :--- | :--- | :--- |
| **Phase 1: RAG Reference Agent** | `2026-12-12` | Pre-commit / initial scaffold | Built `agents/rag_km_agent/` first (keeping `packages/eval_framework/` empty initially) with Gemini (`google-genai`), hybrid ChromaDB + BM25 + RRF retrieval, and a versioned synthetic HR/IT/Security/Legal corpus. |
| **Phase 2–3: Core `eval_framework`, Fixer, UI & Agent #2** | `2026-12-12` – `2026-12-13` | `9e75ae6` → `4e72dcf` | Implemented `eval_framework` (`schemas`, `verifier_engine`, `online_gate`, `fixer_loop`, `trace_store`, `llm_gateway`), `rag-km fix` CLI, FastAPI Trace Viewer, Groq cross-model judge/fixer routing, `it_crm_agent` (Reference Impl #2), and living docs (`FUNCTIONAL_SPEC.md`, `TECHNICAL_DESIGN.md`, `AGENT_ONBOARDING_GUIDE.md`). |
| **Phase 3.5: Security & Trust Hardening (Waves 0–3)** | `2026-12-13` | `3a56895` → `eee0afe` | Triggered by an architecture & security review ("6 design corrections"): JWT/OIDC auth lockdown, tunable vs. protected `policy/` split, fail-closed verifier semantics + circuit breakers, immutable `candidates/<run_id>/` + `active.yaml`, side-effect-safe retries + HITL `approvals`, Statistical Gate v2 (`promote` / `reject` / `inconclusive`), hash-chained `audit_events`, and SQLite WAL resilience. |
| **Phase 4: Reliability, Governance & FinOps Plane (Waves A–E)** | `2026-12-13` – `2026-12-14` | `3c3b115` → `1d190d8` | Built `AgentRegistry` (`eval_framework.agents` entry points), async `EnvironmentAdapter`, tiered CI (`T0/T1/T2`), `PostgresTraceStore` + Alembic + `DurableOutboxSpool` + OTel export, `PostgresJobQueue` (`SKIP LOCKED`) + `ADR_001_JOB_QUEUE.md`, blind human calibration workbench (`D1–D3`), `eval_framework_langgraph` parity helper, and `finance_ops_agent` (Agent #3) + `LOAD_BASELINE_PHASE4.md`. |
| **Phase 3.5 & 4 Acceptance Matrix (221 IDs)** | `2026-12-14` – `2026-12-15` | `be2373e` → `bcee975` | Enforced 1-to-1 `@pytest.mark.acceptance(...)` mapping (`104` P3.5 + `117` P4 = `221`), centralized test fixtures, `docs-lint`, and live `make test-local-docker` PostgreSQL integration tests. |
| **Phase 5: Governed Improvement at Scale (5a–5d)** | `2026-12-15` | `1509572` → `483ae67` | Extended platform across L0–L4: `WS1` OTLP ingest + YAML mapping profiles + PII redaction; `WS2` 4-layer fault attribution; `WS3` Fixer v2 (`60/20/20` split, clustering, Pareto, safety/tier gates); `WS4` signed `RoutingPolicy` + shadow/canary delivery (`1%->5%->25%->100%`) + `<=60s` rollback; `WS5` multi-turn sessions/simulators + `helpdesk_triage_agent` (Agent #4); `WS6` KMS-signed NIST AI RMF evidence packs; `WS7` Postgres RLS (`0003+`) + Helm charts + supply-chain CI. |
| **Phase 5 Acceptance Matrix (231 IDs)** | `2026-12-15` – `2026-12-16` | `d83c3c9` → `c7da39f` + pending CI/doc fix | Expanded from initial 33-ID draft to full **231-ID** Phase 5 plan (`452` total IDs), built 11 shared Phase 5 fixtures, hardened `WS1–WS7` gaps, passed `564` offline tests + `5` live Docker Postgres/RLS tests, and merged `phase5/acceptance-231` into `main` (`c7da39f`), followed by fixing `supply_chain_ci.yml` test selection and consolidating Appendix C. |

---

## 3. Chronological Log of Inputs, Questions, Clarifications & Decisions

### Stage A — Phase 1: Initial RAG Agent Scaffolding (`2026-12-12`)

- **User Input:** Requested building an enterprise RAG system first as Reference Implementation #1, then using it to build a reusable evaluation and self-improvement platform in the same repo (`enterprise-agent-platform/`).
- **LLM Clarifying Questions (`ask_question`):** Asked 4 structured questions covering (1) LLM/embedding backend, (2) retrieval stack, (3) corpus source, and (4) Phase 1 scoping (`packages/eval_framework/` vs. `rag_km_agent/` first).
- **User Decisions:**
  1. Use **Gemini API (`google-genai`)**.
  2. Use **Hybrid retrieval** (ChromaDB dense vectors + BM25 lexical + RRF/recency).
  3. Generate a **synthetic versioned enterprise corpus** (outdated vs. active policies to test grounding & recency).
  4. Build `rag_km_agent` first and keep `packages/eval_framework/` empty until platform specs were shared.
- **Interactive Troubleshooting & Refinements:**
  - User hit `404 NOT_FOUND` on `models/gemini-2.5-flash` → LLM updated model references to `gemini-3.5-flash-lite` and `gemini-embedding-001`.
  - User questioned *"why llm model name was updated in multiple files instead of just one config file"* → Triggered centralizing model defaults and explaining config overrides (`.env` vs. YAML vs. code).
  - User asked *"how to read dense, rerank, rrf and final column in the trace output"* → LLM explained reciprocal rank fusion scoring and retrieval trace diagnostics.

---

### Stage B — Phase 2–3: Platform Spec Review, Core `eval_framework` & Reference Agents (`2026-12-12` – `2026-12-13`)

- **User Input:** Shared the Functional and Technical specs with strict instructions: *"review and suggest next step. if you find some gaps or confusion then ask. don't assume. generate code as per defined spec only."*
- **LLM Gap Audit (8 Items Surfaced):**
  1. Spec assumed Python 3.12 + Postgres/pgvector/Redis/Temporal/Langfuse, whereas workspace had Python 3.10.13 and local ChromaDB.
  2. Cross-model judge isolation required a second LLM family distinct from Gemini.
  3. Existing flat config layout didn't match the spec's versioned `AgentBundle` format (`manifest.yaml`, `prompts/`, `domain_config.yaml`, `verifiers.yaml`).
  4. Package modularity vs. single-file layout.
  5. Underspecified RAG verifier weights/thresholds/timeouts.
  6. Missing Git repo initialization.
  7. Corpus/dataset size below target (`11` docs / `18` tasks vs. `~20` docs / `20–30` tasks).
  8. Role of `interface/` (library-first vs. FastAPI gateway).
- **User Decisions:**
  - Approved **local-first defaults** behind pluggable interfaces.
  - Chose **local Ollama** (`qwen2.5-coder:7b` / `llama3.1:8b`), later adding **Groq** (`openai/gpt-oss-20b` / `gpt-oss-120b`) after testing live API calls and hitting timeout/model-name errors.
  - Approved canonical `AgentBundle` migration, dedicated modules, expanded `~20` docs + `70/30` dataset split + `calibration_rubric.md`, and pushing to `github.com/mdc21/enterprise-agent-platform`.
- **Interactive Calibration & Doc Alignment:**
  - User ran `rag-km ingest`, `rag-km query --gated`, and `rag-km --backend local_hash fix`, noticed `Blocking verifier source_grounding timed out after 802.4ms` and negative/tiny fixer deltas (`-0.0286`, `+0.0094` vs. `+0.03` threshold), and asked *"is this expected why fixer score is less than .003"* → Those real experimental observations later directly motivated **Statistical Gate v2's A/A noise floor** in Phase 3.5.
  - User paused feature work (`2026-12-13T17:31Z`) to create business-friendly `FUNCTIONAL_SPEC.md`, accurate `TECHNICAL_DESIGN.md` (explicitly distinguishing implemented vs. planned like LangGraph/PydanticAI), `IMPLEMENTATION_SUMMARY.md`, and `AGENT_ONBOARDING_GUIDE.md`.

---

### Stage C — Phase 3.5: Security, Trust & Statistical Gate Hardening (`2026-12-13`)

- **User Input:** Provided market/product review plus **6 non-negotiable architectural corrections** and organized execution into **Waves 0–3** before Phase 4:
  1. Identity strictly from verified JWT/OIDC tokens (reject body/header spoofing, `gated: false`, `target_jsonl`, path traversal).
  2. Split `AgentBundle` into **tunable** vs. **protected `policy/`** files with `evaluator_digest` tampering detection.
  3. Fail-closed verifier defaults (`on_error`/`on_timeout`) + `assurance_level` + `ProviderCircuitBreaker`.
  4. Immutable `versions/` + `candidates/<run_id>/` + `active.yaml` alias & rollback.
  5. Side-effect-safe Hook 2 retries (blocked after first mutation) + deterministic `idempotency_key` + HITL `approvals` queue.
  6. Three-outcome Statistical Gate v2 (`promote` / `reject` / `inconclusive`), paired bootstrap 90% CI, and A/A noise floor.
- **Clarifications & Explanations Requested by User:**
  - *"explain structural hook 1 in details and easy manner"* → LLM explained `gate.wrap_tools(...)` structural interception, followed by user requesting *"in future explain the way you did for explaining hook 1"*.
  - *"is there regression testing required to ensure all functionality still works correctly"* → Triggered migration/regression verification (`eee0afe`: legacy SQLite migration, Trace Viewer UI hardening, 384-dim recall).

---

### Stage D — Phase 4: Enterprise Scale & Reliability Plane (`2026-12-13` – `2026-12-14`)

- **User Input:** Defined a 5-wave Phase 4 plan (`Waves A–E`) with explicit deferrals to Phase 5 (OTel ingest, Fault Attribution, Fixer v2, Shadow/Canary, Multi-turn sim, Evidence packs, Helm/K8s) and settled design rules (zero-infra SQLite default, one contract suite per interface, explicit Postgres/Redis ADR).
- **Wave Execution & Decisions:**
  - **Wave A:** Entry-point `AgentRegistry`, async `EnvironmentAdapter`, tiered CI (`T0/T1/T2`), schema versioning.
  - **Wave B:** `PostgresTraceStore` (JSONB + `tenant_id`), `eval-store migrate`, `DurableOutboxSpool`, OTLP exporter + Docker Compose.
  - **Wave C:** `ADR_001_JOB_QUEUE.md` comparing Redis/ARQ vs. PostgreSQL `SKIP LOCKED` (selecting Postgres `eval_jobs` + `SQLiteJobQueue` parity), no-PII queue enforcement, and `REDACTION_JUDGE_IMPACT.md`.
  - **Wave D:** Blind ternary calibration workbench (`D1`), `judge_unverified` gate blocking (`D2`), side-by-side diff UI & `agentctl` parity (`D3`).
  - **Wave E:** `[langgraph]` optional helper (`eval_framework_langgraph`) with HITL `interrupt()` parity, `EphemeralSandboxAdapter`, 3rd reference agent (`finance_ops_agent`), and `LOAD_BASELINE_PHASE4.md` benchmark (`614.9 RPS` gated SQLite; identified outbox connection-per-write bottleneck at `~190 RPS`).

---

### Stage E — Phase 3.5 & 4 Formal Acceptance Test Plan (`221` IDs) (`2026-12-14` – `2026-12-15`)

- **User Input:** Provided the formal 221-ID Acceptance Test Plan (`T35-*` + `T4-*`) and asked for a review and execution plan before coding.
- **LLM Gap Analysis:** Found 9 behavior mismatches (e.g., `/api/health` info exposure, env flag naming, circuit breaker windowing, atomic HITL CAS) and asked 2 clarifying questions:
  1. How to handle live Postgres/Langfuse tests locally without violating the zero-skip meta-test rule.
  2. Whether to rename code/docs (`PLATFORM_ENV`, `PLATFORM_ALLOW_UNGATED`, `judge_unverified`) to match the plan verbatim.
- **User Clarification & Decision:**
  - Align code/specs directly to the plan names.
  - Asked *"what is the tradeoff"* of mock adapters locally when Postgres/Docker exist locally but Langfuse does not → LLM explained mock vs. real wire-protocol/RLS/SQL tradeoffs, leading the user to approve **both**: fast offline mocks in `pytest -q` **plus** a dedicated `make test-local-docker` target against local Docker PostgreSQL (`bcee975`).

---

### Stage F — Phase 5 Spec & 231-ID Acceptance Test Plan (`2026-12-15` – `2026-12-16`)

- **Phase 5 Spec Review (`2026-12-15T10:36Z`):**
  - User requested impact assessment & prerequisites check with *"any queries, pl ask. don't assume"*.
  - LLM surfaced conflicts around `auth.py` tenant API keys, `70/30` vs. `60/20/20` dataset split shrinkage, 3–4 model family requirements, embedding egress policy, KMS signer defaults, and `RPO`/`RTO` targets.
  - **User Decisions:**
    1. Build 5a with synthetic golden trace corpora + OTLP fixtures first (public OTel traces as Step 2).
    2. Use local Ollama (`llama3.1:8b`, `qwen2.5-coder:7b`) + Groq + Gemini for local/dev testing.
    3. Expand RAG & CRM tasks; implement abstract `ProposalStrategy` + LLM/template + DSPy; local Ed25519 dev signer with AWS/GCP/Vault config adapters; `RPO <= 15m`, `RTO <= 1h`; derive capacity targets from `LOAD_BASELINE_PHASE4.md`; full Postgres RLS + Helm multi-tenancy; local-hash/Ollama clustering embeddings by default with hosted opt-in; install `psycopg[binary]` & `alembic` into `.venv`.
  - Result: Implemented `WS1–WS7` (`1509572`..`483ae67`), initially backed by a 33-ID test suite.

- **Phase 5 231-ID Acceptance Test Plan Review (`2026-12-15T23:32Z` – `2026-12-16T00:19Z`):**
  - User provided the 19-page **231-ID Phase 5 Acceptance Test Plan** and asked for impact analysis before execution.
  - LLM identified the delta (`33` IDs → `231` IDs), 11 missing Appendix D fixtures, and 4 conflicts/clarifications (hosted vs. local embeddings default, KMS vs. local signer default, tracefile/pull-connector scope, Appendix C unset defaults, and partner data waiver).
  - **User Decisions:**
    1. Keep **local-hash/Ollama embeddings as default** with explicit opt-in flag to test hosted egress guard; use `FakeKMS` behind KMS interface; test tracefiles and minimal read-only Pull Connector with `FakeTracingBackend`.
    2. Derive Appendix C parameters from `LOAD_BASELINE_PHASE4.md`.
    3. Record a formal **Synthetic-Only Partner Waiver** in `CLAIMS_REGISTER.md` + PR checklist until external partners onboard; use an in-memory mock benchmark adapter for 200 A/A searches; work on a Phase 5 branch (`phase5/acceptance-231`) and merge to `main` after passing tests.
  - **Post-Merge Audit & Follow-Up (`2026-12-16T09:25Z` – `17:15Z`):**
    - Verified all 231 Phase 5 IDs (`452` total across Phases 3.5–5), caught and fixed a pytest `-k` filter bug in `.github/workflows/supply_chain_ci.yml` (`exit=5` → `6 passed`), and consolidated duplicate Appendix C tables in `docs/PHASE5_ACCEPTANCE_TEST_PLAN.md`.

---

## 4. Summary of Key Architectural & Process Takeaways

1. **Specifications were treated as living contracts, not one-off prompts:** Every discrepancy between docs, test plans, and runtime reality was reconciled explicitly before moving to the next phase.
2. **Failures in early experiments directly drove later safeguards:** Real issues observed interactively (`gemini-2.5-flash` 404, Groq model deprecation, `source_grounding` 802 ms timeout, `-0.0286` zero-patch Fixer delta, and `~190 RPS` outbox SQLite lock contention) became concrete requirements in Phase 3.5 and Phase 5.
3. **Strict two-tier test discipline kept velocity high without faking production:**
   - **Tier 1 (Offline CI, `pytest -q`):** `564` deterministic tests, zero skips, zero live LLM/network calls, enforced by `tests/test_acceptance_matrix.py` and `tests/test_framework_isolation.py`.
   - **Tier 2 (Live Local Infra, `make test-local-docker`):** `5` Docker Compose integration tests proving real PostgreSQL, Alembic migrations, `SKIP LOCKED`, OTLP collector ingestion, and non-superuser RLS enforcement.
   - **Explicit Waivers (`[M]` & Synthetic Partner Waiver):** Recorded transparently in `docs/CLAIMS_REGISTER.md` and `.github/PULL_REQUEST_TEMPLATE.md` rather than silently omitted.
