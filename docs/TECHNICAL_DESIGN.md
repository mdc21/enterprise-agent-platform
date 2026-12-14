# Technical Design & Architecture: Enterprise Self-Healing Agentic Platform

> **Scope:** As-built technical design, module contracts, data flow, tech stack, exact runtime versions, model routing, and dependencies as of **Phase 4 Complete (Waves A–E)**.

---

## 1. System Architecture & Data Flow

The platform is organized into **three decoupled operational planes** sharing a single immutable **Versioned Agent Bundle** registry and an auditable **Control & Trace Layer**.

```mermaid
flowchart TB
    subgraph Online["1. Online Runtime Plane (Low-Latency Synchronous)"]
        Client["User / CLI / REST Client"] --> GW["API Gateway (interface/api.py)\nVerified JWT/OIDC + AgentRegistry"]
        GW --> Agent["Domain Agent\n(rag_km | it_crm | finance_ledger)\nNative asyncio or LangGraph"]
        Agent -->|"Mutating / High-Risk Tool"| Hook1["Hook 1: Pre-Action Gate (wrap_tools)\nRBAC, Params, Policy Limits"]
        Hook1 -->|"Allow"| ToolExec["Tool Execution (+ idempotency_key)"]
        Hook1 -->|"Self-Correct"| Agent
        Hook1 -->|"High-Risk / RBAC Violation"| HITL["Halt + HITL Approval Record"]
        ToolExec --> Agent
        Agent -->|"Draft Output"| Hook2["Hook 2: Pre-Delivery Gate\nFail-Closed Verifiers (asyncio.gather + timeout)"]
        Hook2 -->|"Fail & No Committed Mutation"| Agent
        Hook2 -->|"Pass"| Deliver["Deliver Verified Output"]
        Hook2 -->|"Retries Exhausted / Post-Mutation"| Fallback["Safe Fallback Output"]
    end

    subgraph Async["2. Async Monitoring, Outbox & Durable Workers (Non-Blocking)"]
        Deliver --> Outbox["OutboxTraceStore (Local WAL Spool)\n+ PIIRedactor Before Egress"]
        Fallback --> Outbox
        HITL --> TraceStore
        Outbox -->|"Background Shipper"| TraceStore["SQLiteTraceStore (Default)\nor PostgresTraceStore (Multi-Tenant JSONB)"]
        Deliver --> JobQ["DurableJobQueue (IDs Only, Zero PII)\nPostgres SKIP LOCKED | SQLite WAL"]
        JobQ --> Worker["DurableWorker + TokenBucketRateLimiter\nCross-Model LLM Judges (Bounded Concurrency)"]
        Worker --> TraceStore
        Deliver --> OTel["OTel RedactingSpanProxy (semconv 1.29.0)\n-> OTLP / Langfuse + Prometheus Alerts"]
        Worker -->|"Reward < 0.70 / Fallback / HITL"| RegQ["Regression Queue (Reviewed Promotion)"]
        Worker -->|"Uniform + Stratified Streams"| CalQ["Blind Calibration Workbench"]
    end

    subgraph Offline["3. Offline Optimization Plane (CI/CD & Statistical Gate v2)"]
        Train["Train Suite (70% Stable Hash)"] --> Bench["VarianceBenchmarkRunner\n(N=3 Interleaved A/B + Checkpoints)"]
        Val["Hidden Val Suite (30% Stable Hash)"] --> Bench
        Bench --> Cluster["Failure Clustering\n(Delimited Untrusted Text)"]
        Cluster --> Fixer["Fixer Agent\nPatches Tunable Files Only"]
        Fixer --> Cand["isolated candidates/<run_id>/"]
        Cand --> Bench
        Bench --> Gate["Statistical Gate v2\n90% CI | A/A Noise | D2 Judge Calibration"]
        Gate -->|"0: Promote"| Reg["VersionRegistry (active.yaml -> vN+1)"]
        Gate -->|"2: Reject / 3: Inconclusive"| Hold["versions/ Untouched"]
    end

    RegQ -.->|"Reviewed Promote"| Train
```

---

## 2. Repository & Module Design

```text
enterprise-agent-platform/
├── pyproject.toml                         # PEP 621 workspace config, entry points, pytest/ruff settings
├── Dockerfile & docker-compose.yml        # Hardened non-root containers (profiles: core, pg, workers, obs)
├── .github/workflows/                     # Reusable T0/T1/T2 CI promotion gate & nightly A/A + drift checks
├── infra/                                 # OTel Collector (Langfuse OTLP), Prometheus & alert rules
├── docs/                                  # Specs, ADR-001, Onboarding Guide, Schema Migrations, Load Baseline
├── packages/
│   ├── eval_framework/                    # REUSABLE CORE (Zero domain, UI, chromadb, or langgraph imports)
│   │   ├── pyproject.toml                 # Core deps + optional extras [gemini,postgres,otel,redis]
│   │   ├── auth.py                        # Verified JWT/OIDC (HS256 + RS256/JWKS) auth & ^v\d+$ validator
│   │   ├── contracts.py & contract_kit.py # Formal Protocols (AgentTurnCallback, JobQueue) + shared test kit
│   │   ├── registry.py                    # Dynamic AgentRegistry (`eval_framework.agents` entry points)
│   │   ├── agentctl.py & store_cli.py     # Unified `agentctl` & `eval-store` (migrate/retention/erase/verify)
│   │   ├── schemas.py                     # Canonical Pydantic v2 models + schema_version 1.0 + tunable/protected split
│   │   ├── pii_redactor.py                # Deterministic PII scrubbing middleware (egress, storage, telemetry)
│   │   ├── trace_store.py                 # WAL SQLiteTraceStore + hash-chained audit_events + cursor pagination
│   │   ├── postgres_store.py              # Async psycopg3 multi-tenant PostgresTraceStore + Alembic 0001/0002
│   │   ├── outbox.py                      # Bounded local DurableOutboxSpool + OutboxShipper + OutboxTraceStore
│   │   ├── job_queue.py & worker.py       # Postgres SKIP LOCKED / SQLite WAL DurableJobQueue + DLQ + DurableWorker
│   │   ├── rate_limiter.py                # Shared (provider, model) TokenBucketRateLimiter + JudgeConcurrencyLimiter
│   │   ├── telemetry.py                   # PII-redacting OpenTelemetry exporter (GenAI semconv 1.29.0) & metrics
│   │   ├── calibration.py                 # Blind review serialization, dual-stream MAE CIs, weighted kappa
│   │   ├── diff_service.py                # Side-by-side tunable diffs & read-only protected policy checks
│   │   ├── cassettes.py & shadow.py       # Deterministic LLM cassette replay/record + Level 1 ShadowAuditor
│   │   ├── llm_gateway.py                 # Provider-agnostic LLM router + Cross-Model Isolation + Circuit Breaker
│   │   ├── verifier_engine.py             # Fail-closed VerifierEngine, explicit on_error/on_timeout, assurance levels
│   │   ├── online_gate.py                 # Structural Hook 1 (wrap_tools), HITL approvals, side-effect-safe Hook 2
│   │   ├── fixer_tools.py                 # Core patch tools + protected prompt-section guard + human-review tags
│   │   ├── statistical_gate.py            # Statistical Gate v2 + A/A noise floor + D2 judge_unverified gate
│   │   ├── version_registry.py            # Immutable versions/, candidates/<run_id>/, active.yaml & rollback
│   │   ├── fixer_loop.py & audit.py       # Resumable VarianceBenchmarkRunner + FixerOptimizationLoop + audit_report.md
│   │   └── adapters/                      # base.py (async EnvironmentAdapter) + ephemeral_sandbox.py
│   └── eval_framework_langgraph/          # OPTIONAL LANGGRAPH ADAPTER (`[langgraph]` extra, zero core coupling)
│       ├── tool_node.py                   # GatedToolNode on gate.wrap_tools + interrupt()
│       ├── recorder.py                    # ExecutionBundleRecorder from callbacks
│       ├── checkpointer.py                # ApprovalTableCheckpointer wired to TraceStore approvals
│       └── runtime.py                     # LangGraphAgentRunner + create_langgraph_run_agent factory
├── agents/
│   ├── rag_km_agent/                      # REFERENCE IMPL #1 (96 train / 30 val / 1 failures)
│   ├── it_crm_agent/                      # REFERENCE IMPL #2 (34 train / 18 val; native + langgraph_agent.py)
│   └── finance_ledger_agent/              # REFERENCE IMPL #3 (2 train / 3 val; EphemeralSandboxAdapter)
├── interface/
│   ├── api.py                             # Registry-driven FastAPI Gateway (cursor traces, calibration, HITL, diff, jobs)
│   └── static/                            # Zero-build Control Plane UI + vendored diff_viewer.js
└── tests/                                 # 95 automated tests across Waves 0–3 & Phase 4 Waves A–E
```

---

## 3. Core Technical Contracts

### 3.1 Immutable Versioned Agent Bundle (`/versions/vN/`)

Every agent version is stored as a Git-tracked directory loaded via `AgentBundle.from_dir(path)` and written via `bundle.save_to_dir(path)`:

- `manifest.yaml` — Single source of truth for `agent_id`, `version`, `execution_profile`, `model_routing`, `prompt_max_tokens`, `regression_reward_threshold` (`0.70`), `promotion_min_reward_gain` (`0.03`), `calibration_sample_rate` (`0.10`), and `tool_schemas` (including `required_params` and `policy_limits`).
- `prompts/` — Modular Markdown files (`system.md` with named `##` sections, optional `query_rewrite.md`) + `few_shots.json`. Enables targeted section edits without rewriting monolithic prompts.
- `domain_config.yaml` — Domain-specific tunable parameters validated by each agent's Pydantic config model (`RAGDomainConfig` or `ITCRMDomainConfig`).
- `verifiers.yaml` — Declarative list of active verifiers, `mode` (`pre_action`, `pre_delivery`, `async_post`), `kind` (`deterministic`, `fast_llm`, `cross_model_llm`), `weight`, `threshold`, `paired_with`, and `activation_expression`.

### 3.2 Verifier Contract (`packages/eval_framework/verifier_engine.py`)

```python
class Verifier(ABC):
    verifier_id: str
    kind: Literal["deterministic", "fast_llm", "cross_model_llm"]

    def should_run(self, bundle: ExecutionBundle) -> bool: ...
    async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult: ...
```

- **Timeout Fail-Safe & Fail-Closed Defaults:** In `evaluate_stage(..., enforce_blocking_timeout=True)`, non-deterministic verifiers execute under `asyncio.wait_for(..., timeout=blocking_timeout_ms / 1000.0)`. On `TimeoutError`, the verifier is marked `timed_out=True` (never silently `skipped=True`), honors `on_timeout` (`fail_closed`, `degrade`, `fail_open`), logs a `verifier_timeout` audit event, and stamps `assurance_level="failed_closed"` or `"degraded"`. Pre-action verifiers reject `fail_open` at bundle load time (`T35-2-4`).
- **Cross-Model Isolation:** `VerifierEngine.validate_cross_model_isolation()` inspects `manifest.model_routing` before running LLM judges and raises `CrossModelIsolationError` if generator and judge share a model family (`google_gemini`, `openai_gpt`, `meta_llama`, `alibaba_qwen`, `anthropic_claude`, etc.).

### 3.3 Pluggable Environment Adapter Contract (`packages/eval_framework/adapters/base.py`)

```python
class EnvironmentAdapter(ABC):
    async def asetup(self, task_seed: dict[str, Any]) -> None: ...
    async def aget_tools(self) -> dict[str, Callable[..., Any]]: ...
    async def acapture_state(self) -> dict[str, Any]: ...  # must be side-effect-free
    async def ateardown(self) -> None: ...
```

- `RAGSnapshotAdapter` builds a frozen ephemeral ChromaDB (per-trial UUID collection suffix + lock) + BM25 index per trial.
- `ITCRMMockAPIAdapter` seeds deterministic tickets/invoices and optional transient HTTP 503 failure counters.
- `EphemeralSandboxAdapter` provisions an isolated per-trial SQLite database (or pinned non-root Docker container) and destroys it cleanly in `ateardown()`. All adapters pass `verify_environment_adapter_contract()`.

### 3.4 Schema-Validated Fixer Tool Contract (`packages/eval_framework/fixer_tools.py`)

- Every patch tool declares a Pydantic `args_model`. `FixerToolRegistry.apply_patch()` rejects:
  1. Unregistered or arbitrary tool names (`PatchValidationError`)
  2. Out-of-bounds or invalid argument types
  3. Prompt edits exceeding `manifest.prompt_max_tokens`
  4. No-op patches where all specified parameters already match current bundle values
- Every Fixer run produces a unified diff (`difflib.unified_diff`), optional Git branch (`fixer/<agent_id>-<vN+1>`), and `audit_report.md` linking every applied patch to specific failing `trace_id`s.

### 3.5 Hybrid Retrieval Architecture (`agents/rag_km_agent/local_rag.py`)

1. **Dense Vector Search:** ChromaDB cosine index (`hnsw:space: cosine`) populated with L2-normalized `gemini-embedding-001` (768-dim MRL, `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types) or deterministic `LocalHashEmbeddingProvider` (384-dim) for zero-API offline testing.
2. **Lexical Search:** `BM25Okapi` over tokenized title + section heading + tags + chunk text (preserving enterprise tokens such as `SEV-1`, `FIDO2`, `Tier-0`, `$750`), automatically hydrated from ChromaDB across process restarts.
3. **Metadata & RBAC Filtering:** Native ChromaDB `where` filters + BM25 pre-filtering enforcing `access_level` hierarchy (`public < internal < restricted`), `status` (`include_deprecated: false` by default), `department`, `effective_after`, and `tags`.
4. **Fusion, Recency Boost & Reranking:**
   - Weighted RRF: $\text{RRF} = \frac{w_{\text{dense}}}{k + r_{\text{dense}}} + \frac{w_{\text{bm25}}}{k + r_{\text{bm25}}}$ ($k=60$, $w_{\text{dense}}=0.6$, $w_{\text{bm25}}=0.4$)
   - Exponential recency decay bonus (`recency_boost_weight=0.15`, `recency_half_life_days=365`)
   - Second-stage reranking (`lexical_overlap` token/title coverage default; optional `gemini` LLM reranker)

---

## 4. Tech Stack, Runtime Versions & Dependencies

### 4.1 Architectural Stack Status (Strict As-Built vs. Phase 5 Deferred)

| Layer | Spec Option | As-Built (Implemented in Phase 4) | Deferred to Phase 5 |
|---|---|---|---|
| **Language & Schemas** | Python 3.10+ & Pydantic v2 | **Implemented:** Python `3.10.13` & Pydantic `2.14.4` (`schema_version: "1.0"`) | — |
| **Agent Orchestration & State** | Native `asyncio` or LangGraph | **Implemented:** Default native `asyncio` + Pydantic v2 **plus** separate `eval-framework-langgraph` package (`GatedToolNode`, `ExecutionBundleRecorder`, `ApprovalTableCheckpointer`, `create_langgraph_run_agent`) with zero `langgraph` imports in core | Multi-turn synthetic user simulation |
| **LLM Gateway** | Native Router + Rate Limiting | **Implemented:** `LLMGateway` (`gemini/`, `groq/`, `ollama/`, `openai/`, `anthropic/`, `openrouter/`, `mock/`), Cross-Model Isolation, Circuit Breaker, `Retry-After` backoff, Cassette replay/record, and shared `(provider, model)` `TokenBucketRateLimiter` | Optional LiteLLM Proxy deployment |
| **API & Durable Workers** | FastAPI + Durable Queue | **Implemented:** Registry-driven FastAPI `0.162.5` + `PostgresJobQueue` (`SKIP LOCKED`, Alembic `0002`, ADR-001) & `SQLiteJobQueue` (zero-infra default), ID-only jobs, DLQ, and checkpoint-resumable `DurableWorker` | Redis/ARQ adapter if throughput exceeds Postgres (>2k jobs/s) |
| **Trace & Eval Store** | SQLite + PostgreSQL (`JSONB`) + Outbox | **Implemented:** `SQLiteTraceStore` (default), multi-tenant `PostgresTraceStore` (`psycopg3` + Alembic `0001` + optional `pgvector` off by default), `OutboxTraceStore` local WAL spool, `eval-store migrate sqlite-to-postgres`, retention & GDPR erasure | Audit evidence packs |
| **RAG Vector Store** | ChromaDB / `pgvector` | **Implemented:** Local persistent ChromaDB `1.5.9` + `rank-bm25` `0.2.2` (+ optional `pgvector` schema flag) | Qdrant backend adapter |
| **Observability & Control Plane UI** | OpenTelemetry + Zero-Build UI | **Implemented:** PII-redacted OTel `1.46.1` export (GenAI semconv `1.29.0`) to OTLP/Langfuse + Prometheus alerts, plus zero-build Control Plane UI (blind calibration, side-by-side diff, HITL inbox, cursor traces) | 3P OTel/OpenInference ingest, fault attribution |
| **Offline Sandboxing** | Isolated per-trial reset | **Implemented:** `RAGSnapshotAdapter`, `ITCRMMockAPIAdapter`, and `EphemeralSandboxAdapter` (ephemeral SQLite DB / pinned non-root Docker) | Kubernetes / Helm charts |
| **CI/CD Promotion Gate** | Automated PR Gate | **Implemented:** Reusable GitHub Actions `eval_gate_reusable.yml` (T0/T1/T2, fork-safe, CODEOWNERS protected-file check) + nightly A/A & drift checks | Shadow & canary traffic delivery |

> **Integrating External Agents:** See [AGENT_ONBOARDING_GUIDE.md](AGENT_ONBOARDING_GUIDE.md) for the exact step-by-step contract any team (using native Python, LangGraph, PydanticAI, or custom services) needs to plug their agent into `packages/eval_framework/`.

### 4.2 Configured Model Routing Versions (`versions/v1/manifest.yaml`)

| Role | Active Model Spec | Provider | Model Family | Purpose |
|---|---|---|---|---|
| **Generator Agent** | `gemini/gemini-3.5-flash-lite` | Google AI Studio (`google-genai`) | `google_gemini` | Low-latency grounded RAG generation & IT/CRM action planning |
| **Embeddings** | `gemini-embedding-001` (768-dim) | Google AI Studio (`google-genai`) | `google_gemini` | Dense retrieval embeddings (with `local_hash` 384-dim offline fallback) |
| **Fast Blocking Judge** | `groq/openai/gpt-oss-20b` | Groq API (`reasoning_effort=low`) | `openai_gpt` | Hook 2 Pre-Delivery `source_grounding` within 800ms Interactive budget |
| **Cross-Model Async Judge** | `groq/openai/gpt-oss-120b` | Groq API | `openai_gpt` | Stage 2 `recency_conflict`, `abstention_completeness`, `action_completeness` |
| **Fixer Agent** | `groq/openai/gpt-oss-120b` | Groq API | `openai_gpt` | Offline root-cause diagnosis & schema-validated patch synthesis |
| **Local Offline Alternative** | `ollama/llama3.1:8b` | Local Ollama (`http://localhost:11434`) | `meta_llama` | Zero-cost offline cross-model judge/fixer (swap in `manifest.yaml`) |

### 4.3 Pinned Python Dependencies (Verified in `.venv`)

#### Runtime Dependencies (`pyproject.toml` `[project.dependencies]`)

| Package | Constraint (`pyproject.toml`) | Installed Version (`.venv`) | Role |
|---|---|---|---|
| `python` | `>=3.10` | `3.10.13` | Core runtime |
| `google-genai` | `>=1.10.0` | `2.33.0` | Official Google GenAI SDK (Gemini generation & `gemini-embedding-001`) |
| `chromadb` | `>=0.6.0` | `1.5.9` | Persistent & ephemeral cosine dense vector store |
| `rank-bm25` | `>=0.2.2` | `0.2.2` | `BM25Okapi` lexical retrieval index |
| `pydantic` | `>=2.7.0` | `2.14.4` | Strict schema validation for bundles, traces, verifiers & fixer tools |
| `PyYAML` | `>=6.0.1` | `6.0.4` | YAML frontmatter & canonical `AgentBundle` serialization |
| `httpx` | `>=0.27.0` | `0.29.0` | Async HTTP client for Groq, Ollama, OpenAI, Anthropic, OpenRouter & FastAPI tests |
| `fastapi` | `>=0.115.0` | `0.162.5` | Online API Gateway & Trace Viewer REST backend (`starlette 1.7.0`) |
| `uvicorn` | `>=0.30.0` | `0.54.0` | ASGI server for `interface.api:app` |
| `python-dotenv` | `>=1.0.1` | `1.2.4` | `.env` credential loading |
| `rich` | `>=13.7.0` | `15.0.0` | Formatted CLI tables, panels & trace diagnostics |

#### Development & Quality Dependencies (`[project.optional-dependencies.dev]`)

| Package | Constraint | Installed Version | Role |
|---|---|---|---|
| `pytest` | `>=8.0.0` | `9.2.0` | Unit, integration, and end-to-end test runner |
| `pytest-asyncio` | `>=0.24.0` | `1.5.0` | Async verifier, gate & fixer loop tests (`asyncio_mode = "auto"`) |
| `ruff` | `>=0.6.0` | `0.17.7` | Linter & import-sorting enforcement (`line-length = 100`) |

---

## 5. Security, Auditability & Traceability Controls

1. **Verified JWT/OIDC Authentication & RBAC:** `TokenVerifier` extracts `user_id` and `roles` strictly from signed HS256/RS256 bearer token claims (`ConfigDict(extra="forbid")` rejects spoofed body/header fields; `PLATFORM_ENV=dev` + `PLATFORM_ALLOW_UNGATED=1` required for non-production ungated bypass). Version IDs validate against `^v\d+$`.
2. **PII Redaction Before Storage & Egress:** `PIIRedactor` scrubs emails, SSNs, phone numbers, card numbers, and contextual salary disclosures before saving production traces, spooling to `OutboxTraceStore`, or exporting OpenTelemetry spans (`RedactingSpanProxy`). `eval_jobs` queues carry trace IDs only.
3. **Cryptographic Hash-Chained Audit Ledger:** `audit_events` maintains a SHA-256 hash chain (`seq`, `prev_hash`, `payload_digest`, `hash`) protected by SQLite/PostgreSQL triggers and `REVOKE UPDATE, DELETE`. Storing `payload_digest` instead of raw user content allows per-user GDPR erasure and retention purges without breaking `verify-audit-chain`.
4. **Control-Plane & Gate Integrity:** Tunable artifacts are split from protected `policy/` files (`evaluator_digest`). No UI path can bypass a rejected or tampered Statistical Gate v2 verdict; calibration drift or `"insufficient labels"` (`judge_unverified` / `needs_override`) blocks silent promotion; and all promotions, overrides, PRs, and rollbacks record `approved_by`.
5. **Load Baseline & SLOs:** Concurrent gate overhead (`gated_sqlite` and `gated_outbox`) is measured via `scripts/benchmark_gate_overhead.py` writing `baseline.json` and documented with derived SLO targets in [LOAD_BASELINE_PHASE4.md](LOAD_BASELINE_PHASE4.md).
