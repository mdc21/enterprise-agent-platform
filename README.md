# Enterprise Self-Healing Agentic Platform

A reusable, domain-agnostic evaluation and self-improvement platform for enterprise AI agents across **Production (Online)** and **Non-Production (Offline)** environments, with the **Enterprise RAG Knowledge Management Agent** as Reference Implementation #1.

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
    └── rag_km_agent/                      # REFERENCE IMPLEMENTATION #1 (Enterprise RAG)
        ├── config.py                      # Typed RAGDomainConfig & canonical AgentBundle loader
        ├── models.py                      # DocumentChunk, RetrievedChunk, Citation, RAGTrace, RAGResponse
        ├── embeddings.py                  # GeminiEmbeddingProvider (gemini-embedding-001) + local_hash fallback
        ├── ingest.py                      # YAML-frontmatter Markdown loader & section-aware chunker
        ├── local_rag.py                   # LocalRAGEnvironment (ChromaDB + BM25 + RRF) & RAGSnapshotAdapter
        ├── generator.py                   # RAGGeneratorAgent integrated with AgentBundle & ExecutionBundle
        ├── cli.py                         # `rag-km` CLI (ingest, query, --gated, eval-retrieval, benchmark, regressions)
        ├── verifiers/rag_verifiers.py     # 5 RAG verifiers (Citation, Grounding, Recency, Completeness, Efficiency)
        ├── fixer_plugins/retrieval_patch.py # Schema-validated `update_retrieval_config` domain patch tool
        ├── versions/v1/                   # Immutable Git-tracked Agent Bundle
        │   ├── manifest.yaml              # Agent ID, Execution Profile, Model Routing, SLA bounds, tool schemas
        │   ├── prompts/                   # system.md, query_rewrite.md, few_shots.json
        │   ├── domain_config.yaml         # RAG retrieval & embedding parameters
        │   └── verifiers.yaml             # Verifier weights, thresholds/floors, modes, activation rules
        ├── corpus/                        # 21 synthetic enterprise docs (3 version-conflict pairs + 2 RBAC restricted)
        └── datasets/                      # 70/30 Golden Seed split: train.jsonl (21), val.jsonl (9), failures.jsonl, calibration_rubric.md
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
- **Cross-Model Judges & Fixer (default local zero-cost):** `ollama/qwen2.5-coder:7b` (or pull `ollama pull qwen2.5:7b` / `llama3.1:8b` for stronger general-policy reasoning)
- **Fast Free-Tier Cloud Alternative (hits <800ms Interactive blocking budget):** Set `GROQ_API_KEY` in `.env` and switch `fast_judge_model` to `groq/llama-3.1-8b-instant` and `cross_model_judge_model` / `fixer_model` to `groq/llama-3.3-70b-versatile`.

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
```

### 4. Run Tests & Linter

```bash
pytest -v
ruff check packages agents tests
```
