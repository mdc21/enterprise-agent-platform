# Technical Design & Architecture: Enterprise Self-Healing Agentic Platform

> **Scope:** As-built technical design, module contracts, data flow, tech stack, exact runtime versions, model routing, and dependencies as of **Phase 3.5 Wave 3 (Hardened)**.

---

## 1. System Architecture & Data Flow

The platform is organized into **three decoupled operational planes** sharing a single immutable **Versioned Agent Bundle** registry and an auditable **Control & Trace Layer**.

```mermaid
flowchart TB
    subgraph Online["1. Online Runtime Plane (Low-Latency Synchronous)"]
        Client["User / CLI / REST Client"] --> GW["API Gateway (interface/api.py)\nRBAC Header Resolution + Bundle Loader"]
        GW --> Agent["Domain Agent\n(rag_km_agent | it_crm_agent)"]
        Agent -->|"Mutating / High-Risk Tool"| Hook1["Hook 1: Pre-Action Gate\nRBAC, Params, Policy Limits"]
        Hook1 -->|"Allow"| ToolExec["Tool Execution"]
        Hook1 -->|"Self-Correct"| Agent
        Hook1 -->|"High-Risk / RBAC Violation"| HITL["Halt + HITL Escalation"]
        ToolExec --> Agent
        Agent -->|"Draft Output"| Hook2["Hook 2: Pre-Delivery Gate\nBlocking Verifiers (asyncio.gather + timeout)"]
        Hook2 -->|"Fail & Retries Left"| Agent
        Hook2 -->|"Pass"| Deliver["Deliver Verified Output"]
        Hook2 -->|"Retries Exhausted"| Fallback["Safe Fallback Output"]
    end

    subgraph Async["2. Async Monitoring & Capture Plane (Non-Blocking)"]
        Deliver --> EventBus["In-Process Asyncio Task Queue"]
        Fallback --> EventBus
        HITL --> TraceStore
        EventBus --> AsyncV["Background Verifier Workers\nActivation Checks + Cross-Model LLM Judges"]
        AsyncV --> PII["PIIRedactor Middleware"]
        PII --> TraceStore["SQLiteTraceStore + audit_trail.jsonl"]
        AsyncV -->|"Reward < 0.70 or Fallback/HITL"| RegQ["Regression Candidate Queue"]
        AsyncV -->|"10% Sample"| CalQ["Human Calibration Queue"]
    end

    subgraph Offline["3. Offline Optimization Plane (CI/CD & Six-Step Fixer Loop)"]
        Train["Train Suite (70%)\ntrain.jsonl"] --> Bench["VarianceBenchmarkRunner\n(N=3 Trials via EnvironmentAdapter)"]
        Val["Hidden Val Suite (30%)\nval.jsonl"] --> Bench
        Bench --> Cluster["Failure Clustering\n(Grouped by verifier_id + trace_ids)"]
        Cluster --> Fixer["Fixer Agent\nSchema-Validated Core + Domain Patch Tools"]
        Fixer --> Cand["Candidate AgentBundle (vN+1)\n+ Git Branch / Unified Diff"]
        Cand --> Bench
        Bench --> Gate["Promotion Gate\n+0.03 Val Gain | Zero Blocking Regression | <= +15% SLA"]
        Gate --> Audit["versions/vN+1/audit_report.md"]
    end

    RegQ -.->|"Promote to Dataset"| Train
```

---

## 2. Repository & Module Design

```text
enterprise-agent-platform/
├── pyproject.toml                         # PEP 621 workspace config, dependencies, pytest/ruff settings
├── docs/                                  # Living specifications & architecture documentation
│   ├── FUNCTIONAL_SPEC.md                 # Updated Functional Spec & compliance matrix
│   ├── TECHNICAL_DESIGN.md                # This document
│   └── IMPLEMENTATION_SUMMARY.md          # Capabilities proof, live findings & roadmap
├── packages/
│   └── eval_framework/                    # REUSABLE CORE (Standalone package: pyproject.toml, zero RAG/CRM/UI imports)
│       ├── pyproject.toml                 # Lightweight core deps: pydantic, PyYAML, httpx, cryptography (+ [gemini] extra)
│       ├── auth.py                        # Verified JWT/OIDC (HS256 + RS256/JWKS) auth & ^v\d+$ version validator
│       ├── cli.py                         # Core CLI (`eval-framework verify-audit-chain`)
│       ├── dataset_split.py               # Deterministic SHA-256 stable train/val dataset splitter
│       ├── provenance.py                  # Bundle/dataset/judge-prompt digests & Git SHA provenance helpers
│       ├── schemas.py                     # Canonical Pydantic v2 models + tunable/protected AgentBundle YAML/JSON I/O
│       ├── pii_redactor.py                # Deterministic PII scrubbing middleware (traces & judge explanations)
│       ├── trace_store.py                 # WAL SQLiteTraceStore + hash-chained audit_events + triggers + trace_revisions
│       ├── llm_gateway.py                 # Provider-agnostic LLM router + Cross-Model Isolation + Circuit Breaker + Retry-After backoff
│       ├── verifier_engine.py             # Fail-closed VerifierEngine, explicit on_error/on_timeout, assurance levels
│       ├── online_gate.py                 # Structural Hook 1 (wrap_tools), HITL approvals, side-effect-safe Hook 2, bounded Stage 2
│       ├── fixer_tools.py                 # Core Platform Tools + protected prompt-section guard + human-review tagging
│       ├── statistical_gate.py            # Statistical Gate v2 (paired bootstrap 90% CI, A/A noise floor, 3-outcome verdicts)
│       ├── version_registry.py            # Immutable versions/, isolated candidates/<run_id>/, active.yaml alias & rollback
│       ├── audit.py                       # Unified diff, Git branch creation, provenance-stamped audit_report.md renderer
│       ├── fixer_loop.py                  # Concurrent resumable VarianceBenchmarkRunner + interleaved A/B + FixerOptimizationLoop
│       └── adapters/base.py               # EnvironmentAdapter ABC (setup, get_tools, capture_state)
├── agents/
│   ├── rag_km_agent/                      # REFERENCE IMPL #1 (Interactive Read-Only RAG Agent)
│   │   ├── config.py                      # Typed RetrievalConfig, EmbeddingDomainConfig, bundle loader
│   │   ├── models.py                      # DocumentChunk, RetrievedChunk, Citation, RAGTrace, RAGResponse
│   │   ├── embeddings.py                  # GeminiEmbeddingProvider (MRL + L2 norm) + LocalHash fallback
│   │   ├── ingest.py                      # YAML frontmatter parser + section-aware overlap chunker
│   │   ├── local_rag.py                   # LocalRAGEnvironment (ChromaDB + BM25 + RRF + RBAC) + RAGSnapshotAdapter
│   │   ├── generator.py                   # RAGGeneratorAgent emitting canonical ExecutionBundle
│   │   ├── cli.py                         # `rag-km` CLI (ingest, query, --gated, benchmark, fix, regressions)
│   │   ├── verifiers/rag_verifiers.py     # 5 RAG verifiers (Citation, Grounding, Recency, Completeness, Efficiency)
│   │   ├── fixer_plugins/retrieval_patch.py # `update_retrieval_config` schema-validated patch plugin
│   │   ├── corpus/                        # 21 synthetic enterprise policy docs (67 chunks)
│   │   ├── datasets/                      # train.jsonl (21), val.jsonl (9), failures.jsonl, calibration_rubric.md
│   │   └── versions/v1/                   # Immutable AgentBundle (manifest, prompts, domain_config, verifiers)
│   └── it_crm_agent/                      # REFERENCE IMPL #2 (Async/Batch Action-Taking IT/CRM Agent)
│       ├── config.py                      # APIRetryPolicy, ITCRMDomainConfig, bundle loader
│       ├── mock_api_adapter.py            # ITCRMMockAPIAdapter(EnvironmentAdapter) w/ HTTP 503 retry sim
│       ├── agent.py                       # ITCRMAgent integrating Hook 1 Pre-Action Gate & HITL escalation
│       ├── verifiers/crm_verifiers.py     # tool_policy_safety, state_mutation_accuracy, action_completeness
│       ├── fixer_plugins/retry_policy_patch.py # `update_retry_policy` schema-validated patch plugin
│       ├── datasets/                      # train.jsonl (7), val.jsonl (3)
│       └── versions/v1/                   # Immutable AgentBundle (Async/Batch profile + tool policy limits)
├── interface/
│   ├── api.py                             # FastAPI Gateway (Online Gates, Traces, Regressions, Calibration)
│   └── static/index.html                  # Zero-dependency Trace & Eval Viewer Dashboard
└── tests/                                 # 29 automated unit + integration + e2e tests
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

- **Timeout Fail-Safe:** In `evaluate_stage(..., enforce_blocking_timeout=True)`, non-deterministic verifiers execute under `asyncio.wait_for(..., timeout=blocking_timeout_ms / 1000.0)`. On `TimeoutError`, the verifier is marked `timed_out=True, skipped=True`, a `verifier_timeout` audit event is logged, and blocking pass/fail falls back to deterministic verifiers without crashing the user session.
- **Cross-Model Isolation:** `VerifierEngine.validate_cross_model_isolation()` inspects `manifest.model_routing` before running LLM judges and raises `CrossModelIsolationError` if generator and judge share a model family (`google_gemini`, `openai_gpt`, `meta_llama`, `alibaba_qwen`, `anthropic_claude`, etc.).

### 3.3 Pluggable Environment Adapter Contract (`packages/eval_framework/adapters/base.py`)

```python
class EnvironmentAdapter(ABC):
    def setup(self, task_seed: dict[str, Any]) -> None: ...
    def get_tools(self) -> dict[str, Callable[..., Any]]: ...
    def capture_state(self) -> dict[str, Any]: ...
```

- `RAGSnapshotAdapter` builds a frozen in-memory ChromaDB + BM25 index per trial with a SHA-256 corpus hash and exports call history + index stats in `capture_state()`.
- `ITCRMMockAPIAdapter` seeds deterministic tickets/invoices and optional transient HTTP 503 failure counters, exposing REST-like tool callables and exporting all ticket/refund/MFA mutations in `capture_state()`.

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

### 4.1 Architectural Stack Status (Strict As-Built vs. Not Yet Implemented)

> **Important:** Only the **"As-Built (Implemented Today)"** column is currently installed and running in this repository. Items in **"Not Yet Implemented (Optional / Phase 4)"** are architectural targets from the original specification and are **not** installed in `.venv` today.

| Layer | Original Spec Option | As-Built (Implemented Today) | Not Yet Implemented (Optional / Phase 4) |
|---|---|---|---|
| **Language & Schemas** | Python 3.12+ & Pydantic v2 | **Implemented:** Python `3.10.13` (3.10+ compatible) & Pydantic `2.14.4` | Python 3.12 runtime upgrade (code already 3.12-compatible) |
| **Agent Orchestration & State** | LangGraph or PydanticAI | **Implemented (Default):** Native Python `asyncio` + Pydantic v2 state (`ExecutionBundle`, `TrajectoryStep`, `OnlineGateMiddleware`). **LangGraph and PydanticAI are NOT installed or used today.** | **Optional LangGraph adapter (Phase 4):** Pluggable wrapper so teams can choose default `asyncio` + Pydantic v2 **or** LangGraph while keeping `packages/eval_framework/` dependency-free |
| **LLM Gateway** | LiteLLM Proxy | **Implemented:** Native async `LLMGateway` using `google-genai` + `httpx` (supports `gemini/`, `groq/`, `ollama/`, `openai/`, `anthropic/`, `openrouter/`, `mock/`). **LiteLLM Proxy is NOT installed.** | Optional external LiteLLM Proxy server via OpenAI-compatible route |
| **API & Async Workers** | FastAPI + Celery / Temporal | **Implemented:** FastAPI `0.162.5` + Uvicorn `0.54.0` + in-process `asyncio` background tasks. **Celery, Redis, and Temporal are NOT installed.** | Durable distributed workers (Redis + Celery/ARQ or Temporal) |
| **Trace & Eval Store** | PostgreSQL (`pgvector` + JSONB) | **Implemented:** Local `SQLiteTraceStore` (5 SQLite tables) + append-only `audit_trail.jsonl` behind `TraceStore` ABC. **PostgreSQL is NOT installed.** | `PostgresTraceStore(TraceStore)` adapter via Docker Compose |
| **RAG Vector Store** | Qdrant or `pgvector` | **Implemented:** Local persistent ChromaDB `1.5.9` + `rank-bm25` `0.2.2`. **Qdrant and `pgvector` are NOT installed.** | Qdrant / `pgvector` backend adapter behind `LocalRAGEnvironment` |
| **Observability & UI** | OpenTelemetry + Langfuse / Phoenix | **Implemented:** Built-in FastAPI Trace & Eval Viewer (`interface/static/index.html`) + structured `audit_trail.jsonl`. **Langfuse, Phoenix, and OTel exporters are NOT configured.** | OpenTelemetry span export + self-hosted Langfuse |
| **Offline Sandboxing** | Docker / Testcontainers | **Implemented:** Frozen in-memory `RAGSnapshotAdapter` + deterministic `ITCRMMockAPIAdapter`. **Docker / Testcontainers sandboxing is NOT implemented.** | `EphemeralSandboxAdapter` (Docker / Testcontainers reset per trial) |
| **CI/CD Promotion Gate** | Automated PR Gate | **Implemented locally:** `rag-km fix --git-branch` (exit code `0` promoted / `2` rejected) + `audit_report.md`. **GitHub Actions workflow is NOT added yet.** | `.github/workflows/eval_gate.yml` automated PR validation & comment bot |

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

1. **PII Redaction Before Persistence:** `PIIRedactor` scrubs emails, SSNs, phone numbers, 13–16 digit card numbers, and contextual salary disclosures before writing production traces, calibration items, or regression candidates—while preserving legitimate corporate policy numbers (e.g., `$750` stipend, `$400/night`). Per-category redaction counts are recorded in `audit_trail.jsonl`.
2. **RBAC Propagation (Prototype — Hardening in Phase 3.5 Wave 1):** Downstream retrieval filters and Hook 1 Pre-Action tool checks enforce `UserContext.roles`. *Known Wave 0 defect:* `interface/api.py` currently accepts caller-supplied roles/IDs in request bodies and bare `X-User-*` headers; Phase 3.5 Wave 1 replaces this with verified bearer-token identity extraction exclusively.
3. **Append-Only Audit Log (Hash-Chaining Planned in Phase 3.5 Wave 3):** Every persisted trace, evaluation verdict, `verifier_timeout` alert, regression capture/promotion, calibration review, rejected patch, and Fixer run appends a timestamped JSON record to `.eval_store/audit_trail.jsonl` alongside SQLite storage. *Note:* This is currently a plain append-only local file (not yet cryptographically hash-chained or WORM-enforced; hash-chaining is scheduled for Phase 3.5 Wave 3).
4. **Trace-to-Patch Lineage:** Every `vN -> vN+1` candidate bundle writes `versions/vN+1/audit_report.md` tying every validated patch and unified diff line back to exact failing Train `trace_id`s and hidden Validation Promotion Gate metrics.
