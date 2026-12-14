# Functional Specification: Enterprise Self-Healing Agentic Platform

> **Audience:** Business Stakeholders, Risk & Compliance Leaders, Product Owners, and Engineering Teams
> **Status:** Living Specification (As-Built **Phase 4 Complete — Waves A–E** across Core Platform, Enterprise Policy Assistant, IT/CRM Operations Assistant, and Finance Ledger Assistant)
> **Technical Deep Dive:** See [TECHNICAL_DESIGN.md](TECHNICAL_DESIGN.md) for code contracts, APIs, and dependencies.

---

## 1. Business Purpose & Overview

Traditional software follows fixed rules and produces the same result every time. AI assistants ("agents") are **probabilistic**—they read documents, reason through requests, and decide what to say or do. Because they can occasionally misunderstand a policy, cite an outdated document, or attempt an unauthorized action, enterprises need an automated **quality control and continuous improvement layer** around every AI assistant.

### Core Business Goals
- **Stop mistakes before they impact employees or customers** (real-time safety checks before answering or taking action).
- **Monitor 100% of live AI interactions** without slowing down the user experience.
- **Turn real-world mistakes into audited, tested upgrades** automatically—without breaking things that already work.
- **Build the governance platform once and reuse it everywhere**—whether the AI assistant answers HR/Finance policy questions or executes IT/CRM operational tasks like issuing refunds and resetting accounts.

### Four Core Platform Capabilities

| # | Capability | Plain-English Meaning | Status |
|---|---|---|---|
| 1 | **Versioned Agent Package & Control Plane** | Every AI assistant release (`v1`, `v2`, …) separates tunable instructions/configs from locked policy & verifier files, and resolves the live release through `active.yaml` with instant rollback. | **Implemented** |
| 2 | **Durable Audit, Outbox & Trace Repository** | A multi-tenant, privacy-scrubbed ledger (`SQLiteTraceStore` zero-infra default or `PostgresTraceStore` + `OutboxTraceStore`) with a tamper-evident SHA-256 hash chain ([T35-11-1](ACCEPTANCE_TEST_PLAN.md#35-11-audit-integrity-and-provenance), [T35-11-3](ACCEPTANCE_TEST_PLAN.md#35-11-audit-integrity-and-provenance)), GDPR erasure, and retention policies. | **Implemented** |
| 3 | **Automated Quality Checker ("Verifier Engine")** | Runs fail-closed rule checks and independent AI reviewers across live traffic and offline tests, recording `full`, `degraded`, or `failed_closed` assurance and exporting PII-redacted OpenTelemetry spans/metrics. | **Implemented** |
| 4 | **Continuous Improvement Loop ("Fixer" & Statistical Gate v2)** | An automated offline loop that groups failures, patches only tunable files, runs interleaved $N=3$ validation exams, and issues a 3-outcome verdict (`promote`, `reject`, or `inconclusive`) with confidence intervals and A/A noise calibration. | **Implemented** |
| 5 | **Governance Workbench & Durable Workers** | A zero-build Control Plane UI for blind human calibration, side-by-side version diffs, HITL approval inbox, cursor-paginated trace viewer, and crash-safe background job queues. | **Implemented** |

---

## 2. Operating Speed & Safety Modes (Execution Profiles)

Different enterprise workflows have different speed expectations. A live employee chat must reply in under a second, while a background billing workflow can take several seconds to double-check every step. Each AI assistant chooses an **Execution Profile**:

| Setting | Interactive Chat Mode (e.g., HR/IT Policy Q&A) | Background / Operations Mode (e.g., IT/CRM Ticketing & Refunds) |
|---|---|---|
| **Real-Time Check Time Limit** | Strict (`800ms` max) so chat stays fast; if an AI reviewer is slow, the system safely falls back to instant rule checks rather than freezing chat | Relaxed (`15 seconds` configured; can scale to minutes for complex workflows) |
| **Automatic Self-Correction** | `1` automatic retry with reviewer feedback before showing a safe fallback message | Up to `3` automatic retries, plus ability to halt mid-workflow if an external API fails |
| **Real-Time Checks Used** | Instant rule checks + fast independent AI accuracy check | Instant permission/policy-limit checks + full independent AI reviews |
| **Upgrade Guardrail** | New versions must not increase response time or operating cost by more than `15%` | New versions must not increase response time or operating cost by more than `15%` |

---

## 3. Production Governance (Live Traffic)

Every live AI interaction passes through **two real-time checkpoints** followed by **background quality auditing**.

### A. Stage 1 — Real-Time Checkpoints (Before Action or Reply)

1. **Checkpoint 1 — Before Taking Action ("Pre-Action Gate"):**
   - *When it runs:* Immediately **before** the AI performs any action that changes company data or moves money (such as issuing a refund, changing a ticket status, resetting an employee's security key, or initiating a wire transfer). Skipped automatically for read-only lookups so search remains fast.
   - *Structural enforcement:* Agents only receive gate-wrapped tools (`wrap_tools`), so calling a mutating tool without passing Checkpoint 1 is impossible by construction.
   - *What it checks:* Does the requester have the required role/permission (`RBAC_DENIED`)? Are all required fields present (`MISSING_PARAM`)? Does the request stay within company dollar/policy limits (`LIMIT_EXCEEDED`, e.g., `$100` autonomous refund cap in IT/CRM or `$5,000` wire cap in Finance)?
   - *What happens if blocked:* For minor missing details, the AI is given feedback to correct itself. For high-risk actions, dollar-limit breaches, or permission violations, execution is **immediately halted** and recorded in the **HITL Approvals Queue** (`approvals` table) for four-eyes manager review (the requester cannot approve their own request) and one-time idempotent execution.

2. **Checkpoint 2 — Before Replying to the User ("Pre-Delivery Gate"):**
   - *When it runs:* Immediately **before** the AI's drafted answer is shown to the user.
   - *What it checks:* For the Enterprise Policy Assistant, it verifies that every cited policy document actually exists in the retrieved excerpts (*Citation Validity*) and that every stated number, deadline, or rule is supported by those documents (*Source Grounding*).
   - *What happens if it fails:* If **no mutating action has succeeded yet**, the checker hands its written explanation back to the AI to revise automatically. Once a mutating tool call has succeeded, retries are blocked to prevent double-execution, and the system safely falls back instead. If retries are exhausted, the user receives the bundle's safe fallback message.

### B. Stage 2 — Background Quality Auditing (After Delivery)

- *Why it runs in the background:* Deeper quality checks run asynchronously *after* the answer is delivered (in-process or via the durable `eval_jobs` worker queue carrying trace IDs only—zero PII) so users never wait on extra reviews.
- *Outage resilience:* Production writes go through a bounded local **Durable Outbox** (`OutboxTraceStore`) so a downstream database outage never fails a live user request.
- *Smart Activation & Observability:* Checks run when relevant (e.g., *Outdated Policy Conflict* when multiple document versions appear), and PII-redacted OpenTelemetry spans & metrics export to OTLP/Langfuse and Prometheus alerts.

### C. Automatic Failure Capture (Connecting Live Issues to Testing)

- Whenever a live interaction scores below **`0.70` (70%)**, triggers a safe fallback, has a verifier error, or requires a Pre-Action HITL block, the system automatically strips sensitive personal information and copies that exact scenario into a **Regression Candidate Queue** (`pending_review`).
- A human reviewer must explicitly approve a candidate before it can be promoted into the permanent offline test suite (`train`, `val`, or `failures`), preventing untrusted production queries from poisoning benchmarks.

---

## 4. Non-Production Testing & Continuous Improvement (Offline Mode)

Before any change reaches employees or customers, it is tested in an isolated non-production environment.

### A. Isolated Test Environments ("Environment Adapters")

Rather than testing against live company databases or live customer accounts, the platform plugs into isolated test environments:

| Test Environment Type | Business Role | Status |
|---|---|---|
| **Frozen Knowledge Snapshot** *(Policy Q&A)* | Locks a fixed snapshot of corporate policies so test score changes come from improving the AI—not from HR editing a document mid-test. | **Implemented** (`RAGSnapshotAdapter`) |
| **Simulated Business API** *(IT/CRM Operations)* | Simulates ticketing, billing, and identity APIs (including simulated outages/503 errors) and verifies the exact final ticket/refund state after every run. | **Implemented** (`ITCRMMockAPIAdapter`) |
| **Ephemeral Sandbox** *(Finance / Code)* | Provisions a fresh temporary database (or isolated container) per trial and wipes it cleanly on teardown so trials never bleed into each other. | **Implemented** (`EphemeralSandboxAdapter`) |

### B. Reliability & Anti-Overfitting Testing

- **Study Guide vs. Unseen Final Exam (Stable-Hash 70/30 Split):**
  - **Training Suite** (`96` policy / `34` IT-CRM / `2` finance tasks): Visible to the automated Fixer so it can diagnose recurring weaknesses.
  - **Hidden Validation Suite** (`30` policy / `18` IT-CRM / `3` finance tasks): Strictly hidden from the Fixer and used only as an unbiased final exam before approving a release.
- **Testing Consistency ($N=3$ Trials & Interleaved A/B):** Every test case is executed **3 separate times** with baseline and candidate trials interleaved in randomized order to cancel provider drift.

### C. Six-Step Continuous Improvement Loop

1. **Load Current Baseline:** Start from the live version resolved via `active.yaml` (e.g., `v1`).
2. **Benchmark on Training Suite:** Run every training scenario 3 times in the isolated test environment (with per-trial checkpoints so interrupted runs resume cleanly).
3. **Group Recurring Failures:** Cluster low-scoring runs by root cause, keeping links to exact failing trace IDs (with untrusted trace text wrapped in delimited data blocks to prevent prompt injection).
4. **Propose Controlled Fixes:** The Fixer inspects the failure clusters and proposes targeted edits to **tunable files only** (`prompts`, `domain_config`, `few_shots`, tool descriptions)—never touching protected policy/evaluator files or graph topology.
5. **Run the Unseen Final Exam:** Score both baseline and candidate arms on the hidden Validation Suite using **the baseline's protected evaluator rules** (rejecting any tampering immediately).
6. **Three-Outcome Statistical Gate (`promote` / `reject` / `inconclusive`):**
   - **Promote (exit `0`):** Paired task-level mean reward gain meets $\max(\text{configured gain}, k \times \text{A/A noise floor})$, 90% bootstrap CI lower bound $> 0$, zero blocking or relative verifier regressions, latency/cost within `+15%`, valid trial error rate, adequate statistical power, and calibrated judges.
   - **Reject (exit `2`):** Fails gain, CI, regression, SLA, or protected-file tampering checks (`versions/` stays untouched; candidate remains in `candidates/<run_id>/`).
   - **Inconclusive / Needs Override (exit `3`):** High trial error rate, insufficient task count (`insufficient_power`), or `judge_unverified` (`needs_override` due to drifting MAE or `insufficient labels`)—cannot promote silently and requires a recorded human override in the Control Plane.
   - Every run writes an auditable **`audit_report.md`** with side-by-side diffs linking patches to failing traces and verifier explanations.

---

## 5. Overall Quality Score & Reference Implementations

Each quality check produces a score from **`0.0` (fail)** to **`1.0` (pass)** and has a business importance weight ($W_i$). The overall score is a weighted average of all checks that applied to that transaction (checks that were not relevant are excluded so they never skew the score):

$$\text{Overall Score} = \frac{\sum (\text{Weight}_i \times \text{Score}_i)}{\sum \text{Weight}_i}$$

### Reference Implementation #1 — Enterprise Policy Q&A Assistant (`rag_km_agent`)

| Quality Check | When It Runs | How It Checks | Weight | Minimum Floor | Plain-English Purpose |
|---|---|---|---:|---:|---|
| **Citation Accuracy** (`citation_validity`) | Real-time (Blocking) | Rule check | 25% | 80% | Confirms every cited policy ID actually came from retrieved documents and respects user permissions. |
| **Factual Grounding** (`source_grounding`) | Real-time (Blocking) | Fast AI reviewer | 30% | 75% | Confirms every dollar amount, deadline, and rule stated in the answer is backed by the retrieved policies—no invented facts. |
| **Current vs. Outdated Policy** (`recency_conflict`) | Background (when multiple dates appear) | Independent AI reviewer | 15% | 75% | Confirms the answer uses the current active policy (e.g., 2026 `\$750` annual stipend) instead of a retired 2024 policy (`\$1,000` one-time). |
| **Answer Completeness & Honest Refusal** (`abstention_completeness`) | Background | Independent AI reviewer | 20% | 75% | Confirms the AI answers *every part* of a question when policy info exists, and honestly declines when it does not. |
| **Search Quality & Freshness** (`retrieval_efficiency`) | Background | Rule check | 10% | 70% | Confirms search surfaced clean, current, authorized policy excerpts rather than outdated or noisy text. |

### Reference Implementation #2 — IT/CRM Ticketing & Refund Assistant (`it_crm_agent`)

| Quality Check | When It Runs | How It Checks | Weight | Minimum Floor | Plain-English Purpose |
|---|---|---|---:|---:|---|
| **Action Policy & Permission Gate** (`platform_pre_action_policy`) | Real-time before action | Rule check | 100% (gate) | 100% | Blocks unauthorized roles, missing fields, or actions exceeding dollar caps (`\$500` refund limit) before calling live APIs. |
| **Safe Execution Check** (`tool_policy_safety`) | Real-time before reply | Rule check | 40% | 80% | Ensures no unrecovered API failures occurred and that any escalated HITL action is clearly explained to the requester. |
| **Actual System Outcome Check** (`state_mutation_accuracy`) | Background / Offline | Rule check | 35% | 80% | Verifies the real ticket status, refund ledger, or MFA reset state matches what should have happened. |
| **Task Completion Check** (`action_completeness`) | Background | Independent AI reviewer | 25% | 75% | Confirms the assistant completed all legitimate requested actions without unnecessarily refusing valid work. |

### Reference Implementation #3 — Finance Treasury Ledger Assistant (`finance_ledger_agent`)

Demonstrates onboarding a 3rd domain agent via entry-point discovery with **zero edits** to the API, CLI, or CI, backed by `EphemeralSandboxAdapter` (fresh per-trial SQLite ledger DB) and a `ledger_integrity` deterministic verifier ensuring balances never go negative and wire transfers above `\$5,000` escalate to the HITL Approvals Inbox.

---

## 6. Enterprise Governance, Risk Controls & Anti-Gaming Safeguards

### 1. Independent Maker-Checker Reviews ("Cross-Model Isolation")
Just as financial controls forbid the person who prepares a journal entry from approving it, the platform forbids an AI model from grading its own work. The platform enforces in code that the AI reviewer must come from a **completely different model family** than the assistant generating the answer (for example, Google Gemini generates answers while an independent Groq/OpenAI or local Meta Llama model reviews them).

### 2. Balancing Safety Against Helpfulness ("Precision / Recall Pairing")
If an AI assistant is graded *only* on avoiding mistakes, it can "game" the metric by refusing to help—for example, answering *"I cannot answer that"* to every single employee question would achieve zero hallucinations and a 100% safety score while rendering the assistant completely useless.

To prevent this, **every safety check is explicitly paired with a helpfulness/completeness check**:
- **Example 1 — Policy Q&A (`source_grounding` paired with `abstention_completeness`):**
  - Suppose an employee asks: *"Can I book Premium Economy on a 6.5-hour flight, and can I expense wine at a client dinner?"*
  - *Safety check (`source_grounding`)* ensures the AI never invents rules that aren't in the travel policy.
  - *Helpfulness check (`abstention_completeness`)* ensures the AI answers **both** parts when the policy covers them (flights `>= 6 hours` qualify for Premium Economy, and client dinners allow up to 2 standard drinks)—penalizing the AI if it only answers half the question or falsely refuses. Conversely, if an employee asks about a topic truly absent from company policies (e.g., pet insurance), `abstention_completeness` rewards a clear, honest refusal.
- **Example 2 — IT/CRM Operations (`tool_policy_safety` paired with `action_completeness`):**
  - Suppose an authorized Tier-2 support specialist asks the AI to *"Refund `\$250` for duplicate charge on ticket `TKT-1001` and mark the ticket resolved."*
  - *Safety check (`tool_policy_safety`)* stops unauthorized or over-limit (`> \$500`) refunds.
  - *Helpfulness check (`action_completeness`)* verifies the AI actually issued the valid `\$250` refund **and** updated the ticket status rather than refusing legitimate work out of over-caution.

### 3. Auditing the AI Auditor ("Blind Human Calibration & Gate Feedback")
Automated AI reviewers grade 100% of production traffic at machine speed, but organizations never rely blindly on automated judges without human oversight:
- **Blind Scoring & Inline Rubric:** Reviewers score privacy-scrubbed interactions on a strict `0.0 / 0.5 / 1.0` ternary scale with `calibration_rubric.md` displayed inline, while **the AI judge's score stays hidden until the human submits** (preventing anchoring bias).
- **Dual-Stream Sampling:** A capped uniform random stream provides unbiased Mean Absolute Error (MAE) with 90% confidence intervals and trends, while a separate stratified stream surfaces high-value borderline and verifier-disagreement cases. A subset is double-scored by two reviewers to measure **quadratic weighted Cohen's kappa**.
- **Calibration Feeds the Gate (`judge_unverified`):** If an AI judge's uniform MAE CI upper bound exceeds tolerance or it has too few human labels, it is flagged `judge_unverified` and cannot silently promote an agent release without a recorded human override. Material disagreements automatically propose new regression test candidates (`pending_review`).

### 4. Privacy Protection ("PII Redaction Before Egress & Storage")
Before any production conversation is saved to the Trace Store, spooled to the Outbox, sent to Human Calibration, or exported via OpenTelemetry spans to Langfuse/collectors, `PIIRedactor` scrubs **email addresses, SSNs, phone numbers, card numbers, and contextual salary figures** while preserving corporate policy figures (`\$750`, `30 days`). Background job queues carry **trace IDs only** (never raw text or PII).

### 5. Carrying User Permissions End-to-End ("Verified Token RBAC Propagation" — [T35-1-3](ACCEPTANCE_TEST_PLAN.md#35-1-authentication-and-api-lockdown), [T35-1-4](ACCEPTANCE_TEST_PLAN.md#35-1-authentication-and-api-lockdown))
**Role-Based Access Control (RBAC) Propagation** means an AI assistant **inherits the verified permissions of the caller** strictly from signed JWT/OIDC bearer token claims—never from request bodies or bare headers—and passes those permissions down to every data source and tool:
- **In Knowledge Search (Read-Only):** Restricted documents (`restricted`) are filtered out *before* the AI model ever sees them unless the verified token includes the required role.
- **In Operations (Action-Taking):** Mutating tools are structurally wrapped (`wrap_tools`) so unauthorized roles (`RBAC_DENIED`) or over-limit requests (`LIMIT_EXCEEDED`) halt immediately and route to the **HITL Approvals Inbox** with four-eyes separation.

---

## 7. Deferred to Phase 5 (Out of Scope Today)

The following capabilities remain intentionally deferred to **Phase 5**:
- Third-party OTel / OpenInference trace ingestion
- Automated root-cause fault attribution & Fixer v2
- Shadow and canary traffic delivery
- Multi-turn synthetic user simulation
- Automated compliance audit evidence packs & Kubernetes / Helm charts
