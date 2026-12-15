# Phase 5 Acceptance Test Plan (`T5-*`)

> **Companion to:** [PHASE5_SPEC.md](PHASE5_SPEC.md)  
> **Conventions:** Every Phase 5 requirement has deterministic offline tests tagged `@pytest.mark.acceptance("T5-...")` using fixed seeds, `FakeClock`, `ScriptedGateway`, and zero live LLM calls (no `.skip` markers). Live external checks belong strictly to explicit optional targets.

---

## 5.1 WS1: Trace Ingestion & Interoperability

- **T5-WS1-1 [S]** Unauthenticated or wrong-tenant API-key calls to `POST /v1/traces` return `401`/`403`; valid tenant API key persists exclusively under that tenant.
- **T5-WS1-2 [I]** OTLP HTTP/JSON & protobuf spans follow pinned GenAI semantic conventions and reconstruct `ExecutionBundle` turns, `trajectory`, `tool_calls`, tokens, cost, and latency.
- **T5-WS1-3 [I]** Declarative YAML mapping profiles (`LangGraph`, `PydanticAI`, `CrewAI`, `Google ADK`, `OpenAI GenAI SDK`) achieve `>= 95%` required-field fidelity across golden traces with zero Python code edits per profile.
- **T5-WS1-4 [S]** Re-ingesting an identical source `trace_id` / span batch produces idempotent upserts (no duplicate trace revisions); `PIIRedactor` scrubs emails, SSNs, phone numbers, cards, and disallowed attributes *before* persistence or logging.
- **T5-WS1-5 [I]** Budgeted sampling (`R1.6`) retains 100% of failing/flagged traces + sampled passing metadata within configured byte/count budget.
- **T5-WS1-6 [U]** Verifiers declaring `requires_artifacts` report `not_evaluatable` (never silently `passed` or `skipped`) when ingested traces omit required domain artifacts.
- **T5-WS1-7 [I]** `R1.8` exports sanitized ingested traces into reviewed benchmark candidates; `R1.9` reports per-agent capability levels (`L0..L4`) and disables `L3` offline gate when no `EnvironmentAdapter` exists.
- **T5-WS1-8 [I]** File import (`agentctl ingest-traces`) ingests OTLP JSON & JSONL files, records `source_file_sha256`, enforces retention deletion, and stores zero raw secrets.

## 5.2 WS2: Fault Attribution

- **T5-WS2-1 [U]** `AttributionRecord` ranks causes from the 8-class taxonomy (`INSTRUCTION`, `RETRIEVAL`, `TOOL`, `ENVIRONMENT`, `MODEL`, `JUDGE`, `SPEC`, `UNKNOWN`) with evidence pointers (`span_id`, explanation, artifact) and method (`deterministic`, `counterfactual`, `llm`, `human`).
- **T5-WS2-2 [I]** Layer 1 deterministic rules classify injected `429`/`404`/timeout judge errors as `ENVIRONMENT` or `JUDGE` and exclude them from Fixer inputs and agent reward penalties (`R2.5`).
- **T5-WS2-3 [I]** Layer 2 counterfactual replay with gold context/stubbed tool shifts a failing trace from `INSTRUCTION`/`UNKNOWN` to `RETRIEVAL` or `TOOL`.
- **T5-WS2-4 [U]** Layer 3 attribution LLM rejects same-family `generator` or `judge` models (`enforce_attribution_isolation`), reduces confidence when target verifiers are `judge_unverified`, and enforces `[0.8]` per-class precision threshold (below threshold falls back to human triage).
- **T5-WS2-5 [I]** Synthetic `[200]`-failure benchmark produces per-class precision & recall report and surfaces top cause cleanly in audit reports & trace viewer (`R2.6`, `R2.7`).

## 5.3 WS3: Fixer v2 & Governed Search

- **T5-WS3-1 [U]** `dataset_split.py` deterministically assigns `60 / 20 / 20` (`train` / `dev` / `test`); expanded RAG (`>= 150`) & CRM (`>= 75`) datasets preserve `>= 30` / `>= 15` `test` tasks with zero overlap; test-set attempt counter switches to `propose_only` after `[5]` attempts (`R3.1`).
- **T5-WS3-2 [I]** Redacted failure clustering with local-hash/Ollama default embeddings produces deterministic cluster IDs; hosted embedding switch fails closed when tenant policy forbids egress.
- **T5-WS3-3 [I]** `ProposalStrategy` registry executes internal LLM Fixer, deterministic templates, and DSPy adapter; non-conflicting patches merge while conflicting target sections stay separate; test split is never read before final candidate selection (`R3.4` leak check).
- **T5-WS3-4 [S]** Guard-set safety regression check rejects any candidate regressing prior fixed/safety cases (`R3.5`); rejected-patch hash/embedding guard skips repeat proposals (`R3.8`); secret/injection/policy scanner blocks unsafe patches (`R3.9`).
- **T5-WS3-5 [I]** Policy Tiers `0..3` enforce approval requirements (`Tier 0` optional, `Tier 1` reviewer, `Tier 2` two-person + rec only, `Tier 3` drafts GitHub issue without code patch); Pareto frontier reports constrained cost/latency trade-offs; `GitProvider` generates PR branch `fixer/<run_id>` with audit summary (`R3.6`, `R3.7`, `R3.10`, `R3.11`).

## 5.4 WS4: Progressive Delivery & Auto-Rollback

- **T5-WS4-1 [I]** Weighted sticky routing (`v1: 90, v2: 10`), freeze windows, single-active-deployment lock, and global kill switch (`R4.8`) work identically across **library**, **sidecar**, and **gateway** adapters via the shared conformance suite (`R4.1`).
- **T5-WS4-2 [S]** Library router serves last-known-good signed policy on control-plane outage and falls back safely to baseline `active_version` on signature/expiry failure.
- **T5-WS4-3 [I]** Shadow mode (`R4.3`) refuses execution on adapters with `supports_dry_run=False`, stubs mutating tools on dry-run adapters while still evaluating Hook 1, produces zero state mutations (`ITCRMMockAPIAdapter`), and never delivers shadow outputs to callers.
- **T5-WS4-4 [E]** Sequential canary (`1% -> 5% -> 25% -> 100%`) halts at `25%` for Tier 1+ pending approval; A/A sequential monitoring keeps false-alarm rollback `<= 5%`; injected guardrail breach restores previous weights within `<= 60s` (simulated clock), fires owner alert, retains `1–5%` 14-day holdback, and writes signed stage snapshots (`R4.4–R4.9`).

## 5.5 WS5: Multi-Turn Sessions & Simulation

- **T5-WS5-1 [I]** Schema `v2.0` upgrades legacy `1.0` bundles cleanly and persists `SessionRecord` linked across turns by `session_id` & `turn_index` (`R5.1`).
- **T5-WS5-2 [U]** Seeded scripted, rule-based, and isolated-family LLM `UserSimulator` implementations reproduce identical transcripts from a seed; same-family/same-provider (strict mode) simulator raises isolation error; Fixer cannot touch protected simulator prompts (`R5.2`, `R5.3`).
- **T5-WS5-3 [I]** Session-scoped verifiers catch trajectory loops, redundant calls, recovery failures, and escalation defects; first-bad-turn localization pinpoints exact failing turn; simulator validity report compares synthetic vs real sessions (`R5.4–R5.8`).
- **T5-WS5-4 [E]** Multi-turn reference agent (`helpdesk_triage_agent`) passes `EnvironmentAdapter` contract, online `OnlineGateMiddleware`, and scenario-level `evaluate_statistical_gate_v2` (`R5.9`).

## 5.6 WS6: Signed Audit Evidence Packs

- **T5-WS6-1 [I]** Content-addressed Evidence Pack contains full digest manifest, gate stats, calibration status, HITL approvals, attribution summary, deployment/rollback records, redaction stats, and `verify_audit_chain` result (`R6.1`).
- **T5-WS6-2 [S]** Default packs contain zero raw payloads (metadata/digests only; `raw` export requires explicit admin approval); legal-hold prevents retention purge (`R6.5`, `R6.7`).
- **T5-WS6-3 [I]** `KeySigner` signs with Local Ed25519 dev signer (`aws_kms`, `gcp_kms`, `vault_transit` config adapters tested via mock KMS clients); `agentctl verify-pack` passes valid packs, rejects 1-byte tampering offline, renders JSON + HTML, maps controls to editable NIST AI RMF template, and replay kit reproduces original gate verdict within `[2 min]` SLA (`R6.2–R6.6`).

## 5.7 WS7: Enterprise Operations & Multi-Tenancy

- **T5-WS7-1 [S]** PostgreSQL RLS migration (`0003+`) + runtime tenant setter block cross-tenant `SELECT`/`COUNT`/`UPDATE`/`DELETE` via negative isolation tests across stores, queues, and API routes (`R7.2`).
- **T5-WS7-2 [I]** Per-tenant provider quotas/rate limits, data-residency flags, OIDC group-to-role mapping, and optional SCIM user/group sync function cleanly (`R7.2`, `R7.3`).
- **T5-WS7-3 [C]** Helm chart lint/template validation (`self-hosted` & `vendor-hosted`), securityContext/NetworkPolicy checks, SBOM & image signing CI workflow definitions, and operator alert rules/dashboards validate cleanly (`R7.1`, `R7.5`, `R7.7`).
- **T5-WS7-4 [E]** Backup/restore drill (mocked/local Docker Postgres PITR/dump) restores full DB within `RTO<=1h`/`RPO<=15m` bounds with intact audit hash chain; `n-1` schema (`1.0 -> 2.0`) upgrade runs zero-downtime; pooled `DurableOutboxSpool` load check meets Phase 5 throughput target (`R7.4`, `R7.6`, `R7.8`).
