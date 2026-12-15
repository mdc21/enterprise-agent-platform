# Enterprise Self-Healing Agentic Platform

A reusable, domain-agnostic evaluation and self-improvement platform for enterprise AI agents across **Production (Online)** and **Non-Production (Offline)** environments, with **Enterprise RAG Knowledge Management (`rag_km_agent`)** as Reference Implementation #1 and **IT/CRM Ticketing & Refunds (`it_crm_agent`)** as Reference Implementation #2.

## Documentation & Specifications

- [docs/FUNCTIONAL_SPEC.md](docs/FUNCTIONAL_SPEC.md) — Business-oriented Functional Specification & governance safeguards
- [docs/TECHNICAL_DESIGN.md](docs/TECHNICAL_DESIGN.md) — As-built Technical Architecture, strict implemented vs. planned matrix, versions & dependencies
- [docs/IMPLEMENTATION_SUMMARY.md](docs/IMPLEMENTATION_SUMMARY.md) — Implemented functionality, verified capabilities & known hardening gaps
- [docs/AGENT_ONBOARDING_GUIDE.md](docs/AGENT_ONBOARDING_GUIDE.md) — Step-by-step guide for external teams (native Python `asyncio`, LangGraph, PydanticAI, custom services) to integrate with `eval_framework`
- [docs/ACCEPTANCE_TEST_PLAN.md](docs/ACCEPTANCE_TEST_PLAN.md) — 221-test Acceptance Test Plan covering Phase 3.5 and Phase 4 (`T35-*` / `T4-*`)
- [docs/CLAIMS_REGISTER.md](docs/CLAIMS_REGISTER.md) — Claims-to-Test-ID traceability & qualification register (`T35-0.2-2`)
- [docs/PHASE3_5_HARDENING.md](docs/PHASE3_5_HARDENING.md) — Phase 3.5 architectural & security hardening waves (6 design corrections)
- [docs/PHASE4_ROADMAP.md](docs/PHASE4_ROADMAP.md) — Phase 4 roadmap (FinOps cost control, LangGraph/REST connectors, Day-2 Ops, On-Prem stack)

## Repository Layout

```text
enterprise-agent-platform/
├── pyproject.toml                         # Shared workspace config & dependencies
├── .env.example                           # Environment variable template
├── packages/
│   └── eval_framework/                    # REUSABLE CORE (Zero RAG-specific code)
│       ├── schemas.py                     # AgentBundle, ExecutionBundle, VerifierResult, FixerRunReport
│       ├── pii_redactor.py                # PII Redaction Middleware (emails, SSNs, phones, cards, salaries)
│       ├── trace_store.py                 # SQLite + JSONL TraceStore, Regression Queue, Human Calibration Queue
│       ├── llm_gateway.py                 # Provider-agnostic router enforcing Cross-Model Judge Isolation
│       ├── verifier_engine.py             # Async VerifierEngine, activation checks, timeout fail-safe, reward math
│       ├── online_gate.py                 # Hook 1 (Pre-Action), Hook 2 (Pre-Delivery), Stage 2 Async Grading
│       ├── fixer_tools.py                 # Schema-validated Core Platform Tools + Domain Plugin Tool registry
│       ├── audit.py                       # Unified diff, Git branch helper, traceable audit_report.md
│       ├── fixer_loop.py                  # N=3 VarianceBenchmarkRunner, Six-Step Fixer Loop, Promotion Gate
│       └── adapters/base.py               # Pluggable EnvironmentAdapter (setup, get_tools, capture_state)
│
└── agents/
    ├── rag_km_agent/                      # REFERENCE IMPLEMENTATION #1 (Enterprise RAG)
    │   ├── config.py                      # Typed RAGDomainConfig & canonical AgentBundle loader
    │   ├── models.py                      # DocumentChunk, RetrievedChunk, Citation, RAGTrace, RAGResponse
    │   ├── embeddings.py                  # GeminiEmbeddingProvider (gemini-embedding-001) + local_hash fallback
    │   ├── ingest.py                      # YAML-frontmatter Markdown loader & section-aware chunker
    │   ├── local_rag.py                   # LocalRAGEnvironment (ChromaDB + BM25 + RRF) & RAGSnapshotAdapter
    │   ├── generator.py                   # RAGGeneratorAgent integrated with AgentBundle & ExecutionBundle
    │   ├── cli.py                         # `rag-km` CLI (ingest, query, --gated, benchmark, fix, regressions)
    │   ├── verifiers/rag_verifiers.py     # 5 RAG verifiers (Citation, Grounding, Recency, Completeness, Efficiency)
    │   ├── fixer_plugins/retrieval_patch.py # Schema-validated `update_retrieval_config` domain patch tool
    │   ├── versions/v1/                   # Immutable Git-tracked Agent Bundle (manifest, prompts, domain_config, verifiers)
    │   ├── corpus/                        # 21 synthetic enterprise docs (3 version-conflict pairs + 2 RBAC restricted)
    │   └── datasets/                      # 70/30 Golden Seed split: train.jsonl (21), val.jsonl (9), failures.jsonl, calibration_rubric.md
    │
    └── it_crm_agent/                      # REFERENCE IMPLEMENTATION #2 (IT/CRM Ticketing & Refunds)
        ├── mock_api_adapter.py            # ITCRMMockAPIAdapter (EnvironmentAdapter with REST retries & state tracking)
        ├── agent.py                       # ITCRMAgent with Hook 1 Pre-Action RBAC/Policy Limit HITL Gate
        ├── verifiers/crm_verifiers.py     # tool_policy_safety, state_mutation_accuracy, action_completeness
        ├── fixer_plugins/retry_policy_patch.py # Schema-validated `update_retry_policy` domain patch tool
        ├── versions/v1/                   # Async/Batch Agent Bundle (3 retries, tool_schemas with policy limits)
        └── datasets/                      # 70/30 Golden Seed split: train.jsonl (7), val.jsonl (3)

interface/
├── api.py                                 # FastAPI Gateway (Online Gates, Traces, Regressions, Calibration)
└── static/index.html                      # Interactive Trace & Eval Viewer Dashboard
```

## Quick Start

### 1. Environment & Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# Set GEMINI_API_KEY in .env (and optionally GROQ_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY)
```

### 2. Cross-Model Judge Configuration

Edit `agents/rag_km_agent/versions/v1/manifest.yaml` (single source of truth for model routing):
- **Generator:** `gemini/gemini-3.5-flash-lite`
- **Fast Blocking Judge (default, <800ms Interactive SLA):** `groq/openai/gpt-oss-20b` (`openai_gpt`, isolated from `google_gemini`)
- **Cross-Model Async Judges & Fixer (default):** `groq/openai/gpt-oss-120b`
- **Offline Local Alternative:** Switch judge/fixer fields in `manifest.yaml` to `ollama/llama3.1:8b` (requires no API key).

### 3. Ingest & Run

```bash
# Ingest 21 enterprise policy documents
rag-km ingest

# Standard RAG query with trace
rag-km query "What is the current home office stipend and in-office attendance policy?" --show-trace

# Online Gated mode (Hook 2 Pre-Delivery Gate + retry/fallback + Stage 2 Async Grading + TraceStore)
rag-km query "What is the current home office stipend?" --gated

# Inspect captured Regression Candidate Queue
rag-km regressions

# Run fast retrieval smoke eval (21 train / 9 val)
rag-km --backend local_hash eval-retrieval --dataset val

# Run N=3 variance-aware offline benchmark via RAGSnapshotAdapter
rag-km --backend local_hash benchmark --dataset val --trials 3 --limit 2

# Run Six-Step Fixer Loop (v1 -> v2 + Git branch + audit_report.md)
rag-km fix --trials 3 --train-limit 5 --val-limit 3 --git-branch

# Launch FastAPI Gateway & Interactive Trace Viewer UI (http://localhost:8000)
uvicorn interface.api:app --reload --port 8000
```

### 4. Run Tests & Linter

```bash
# Offline test suite (unit, integration, security, contract, & 221 acceptance tests)
pytest -q

# Acceptance coverage matrix check (Phase 3.5 + Phase 4)
make acceptance-matrix
make test-acceptance

# Linter & documentation claims check
make lint

# Live local Docker + PostgreSQL + local OTel Collector integration test
# (uses docker-compose.yml + docker-compose.local-test.yml; no external Langfuse needed)
make test-local-docker
```
