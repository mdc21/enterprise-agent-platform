# Functional Specification: Enterprise Self-Healing Agentic Platform

> **Audience:** Business Stakeholders, Risk & Compliance Leaders, Product Owners, and Engineering Teams
> **Status:** Living Specification (As-Built v1.0 across Core Platform, Enterprise Policy Assistant, and IT/CRM Operations Assistant)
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
| 1 | **Versioned Agent Package** | Every AI assistant release (`v1`, `v2`, …) bundles its instructions, rules, approved tools, and quality checks in one locked, auditable folder—just like versioned financial policies. | **Implemented** |
| 2 | **Audit & Trace Repository** | A central, privacy-scrubbed ledger recording every question asked, every document read or action taken, the final answer, quality scores, written explanations, response time, and cost. | **Implemented** *(Local SQLite + append-only audit log; Postgres-ready)* |
| 3 | **Automated Quality Checker ("Verifier Engine")** | Runs the exact same rule checks and independent AI reviewers across live production traffic and pre-release testing, producing a clear `0%–100%` (`0.0–1.0`) score and a plain-English explanation for every check. | **Implemented** |
| 4 | **Continuous Improvement Loop ("Fixer")** | An automated offline review cycle that groups recurring failures, proposes targeted rule or configuration fixes, tests them against an unseen test set, and promotes an upgrade only if it proves measurable improvement with zero safety regressions. | **Implemented** |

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
   - *When it runs:* Immediately **before** the AI performs any action that changes company data or moves money (such as issuing a refund, changing a ticket status, or resetting an employee's security key). Skipped automatically for read-only lookups so search remains fast.
   - *What it checks:* Does the requester have the required role/permission? Are all required fields present? Does the request stay within company dollar/policy limits (for example, automated refunds capped at `\$500`)?
   - *What happens if blocked:* For minor missing details, the AI is given feedback to correct itself. For high-risk actions, dollar-limit breaches, or permission violations, execution is **immediately halted** and escalated for **Human-in-the-Loop (HITL) manager approval**, ensuring no unauthorized change touches production systems.

2. **Checkpoint 2 — Before Replying to the User ("Pre-Delivery Gate"):**
   - *When it runs:* Immediately **before** the AI's drafted answer is shown to the user.
   - *What it checks:* For the Enterprise Policy Assistant, it verifies that every cited policy document actually exists in the retrieved excerpts (*Citation Validity*) and that every stated number, deadline, or rule is supported by those documents (*Source Grounding*).
   - *What happens if it fails:* The checker hands its written explanation back to the AI so it can revise its answer automatically (up to the profile's retry limit). If the revised draft still fails, the user receives a safe fallback message directing them to the policy owner instead of an unverified guess.

### B. Stage 2 — Background Quality Auditing (After Delivery)

- *Why it runs in the background:* Deeper quality checks run immediately *after* the answer is delivered so users never wait on extra reviews.
- *Smart Activation:* Checks only run when relevant—for example, the *Outdated Policy Conflict* check runs only when the search pulled documents from different effective dates or superseded versions, avoiding wasted review cost.
- *Full Auditability:* Every score, written explanation, response time, and cost is saved to the Audit Repository.

### C. Automatic Failure Capture (Connecting Live Issues to Testing)

- Whenever a live interaction scores below **`0.70` (70%)**, triggers a safe fallback, or requires a Pre-Action HITL block, the system automatically strips sensitive personal information and copies that exact scenario into a **Regression Candidate Queue**.
- Operations teams can review and promote real production edge cases into the permanent test suite so once fixed, the same mistake never returns.

---

## 4. Non-Production Testing & Continuous Improvement (Offline Mode)

Before any change reaches employees or customers, it is tested in an isolated non-production environment.

### A. Isolated Test Environments ("Environment Adapters")

Rather than testing against live company databases or live customer accounts, the platform plugs into isolated test environments:

| Test Environment Type | Business Role | Status |
|---|---|---|
| **Frozen Knowledge Snapshot** *(Policy Q&A)* | Locks a fixed snapshot of corporate policies so test score changes come from improving the AI—not from HR editing a document mid-test. | **Implemented** (`RAGSnapshotAdapter`) |
| **Simulated Business API** *(IT/CRM Operations)* | Simulates ticketing, billing, and identity APIs (including simulated outages/503 errors) and verifies the exact final ticket/refund state after every run. | **Implemented** (`ITCRMMockAPIAdapter`) |
| **Ephemeral Sandbox** *(Code / Finance)* | Temporary containerized databases reset cleanly between runs. | **Planned (Phase 4)** |

### B. Reliability & Anti-Overfitting Testing

- **Study Guide vs. Unseen Final Exam (70/30 Split):**
  - **70% Training Suite** (21 policy scenarios / 7 IT-CRM scenarios): Visible to the automated Fixer so it can diagnose recurring weaknesses.
  - **30% Hidden Validation Suite** (9 policy scenarios / 3 IT-CRM scenarios): Strictly hidden from the Fixer and used only as an unbiased final exam before approving a release.
- **Testing Consistency ($N=3$ Trials):** Because AI responses can vary slightly from run to run, every test case is executed **3 separate times**. The platform tracks the **average score**, **worst-case (minimum) score**, and **consistency (variance)**—ensuring a lucky single pass never masks an unreliable assistant.

### C. Six-Step Continuous Improvement Loop

1. **Load Current Baseline:** Start from the live production version (`v1`).
2. **Benchmark on Training Suite:** Run every training scenario 3 times in the isolated test environment.
3. **Group Recurring Failures:** Cluster low-scoring runs by root cause (for example, *"cited deprecated 2024 stipend"* or *"failed during temporary billing API outage"*), keeping links to the exact failing trace IDs.
4. **Propose Controlled Fixes:** The Fixer inspects the failure clusters and proposes targeted edits using **only pre-approved, bounded tools** (it can never write arbitrary software code or make empty/no-op edits):
   - *General Controls:* Refine a specific instruction section (within strict length limits), add a curated example, or clarify a tool description.
   - *Domain Controls:* Adjust search settings (e.g., how many policy excerpts to retrieve or how strongly to prefer newer policies) for Policy Q&A, or tune API retry counts for IT/CRM workflows.
5. **Run the Unseen Final Exam:** Test both the current version (`v1`) and the proposed upgrade (`v2`) 3 times each on the strictly hidden Validation Suite.
6. **Automated Release Gate ("Promotion Gate"):** Approve `v2` **only if ALL three business criteria pass**:
   - Overall quality on the unseen Validation Suite improves by **at least `+0.03` (+3 percentage points)** (filtering out minor random noise).
   - **Zero safety/blocking checks** drop below their minimum floor threshold.
   - Average response time and operating cost increase by **no more than `15%`**.
   - Every run writes a plain-English **`audit_report.md`** with an exact side-by-side diff linking each change back to the specific failing transactions it was meant to fix.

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

### 3. Auditing the AI Auditor ("Human Calibration & Volume-Aware Sampling")
Automated AI reviewers grade 100% of production traffic at machine speed, but organizations should never rely blindly on automated judges without human oversight.
- **How it works:** A configurable slice of live, privacy-scrubbed transactions is automatically routed to a **Human Calibration Queue** so internal domain experts (HR, Legal, InfoSec, Finance) independently score the same interactions (`0.0`, `0.5`, or `1.0`) using a shared one-page scoring guide (`calibration_rubric.md`).
- **Why sampling scales with volume:** In an initial pilot (say 100–500 queries/week), reviewing **5–10%** manually is practical. At enterprise scale (e.g., 50,000 queries/week), reviewing 10% (`5,000` items/week) is **not humanly feasible**—so the sampling rate is configurable per agent (`calibration_sample_rate` in `manifest.yaml`) to target a realistic, statistically meaningful audit workload (for example, `0.5%–1%` or a capped weekly sample of ~100–200 transactions).
- **Business value:** Comparing human scores against AI reviewer scores quantifies **judge-to-human agreement** (mean error and agreement rate). It gives risk/compliance teams auditable proof that automated monitoring aligns with company judgment and alerts teams whenever a judge's scoring criteria need recalibration.

### 4. Privacy Protection ("PII Redaction Middleware")
Before any production conversation is saved to the Audit Repository, sent to Human Calibration, or promoted into offline testing, an automated privacy filter masks sensitive employee data—including **email addresses, Social Security numbers, phone numbers, payment card numbers, and personal salary figures**—while leaving general corporate policy numbers (such as a `\$750` ergonomic stipend or `\$400/night` hotel limit) intact for accurate auditing.

### 5. Carrying User Permissions End-to-End ("RBAC Propagation")
**Role-Based Access Control (RBAC) Propagation** means an AI assistant **inherits the exact permissions of the person talking to it** and passes those permissions all the way down to every data source and business tool it touches. An employee must never be able to use the AI as a backdoor to view confidential data or execute restricted actions they aren't authorized to perform themselves:
- **In Knowledge Search (Read-Only):** Every corporate document carries a classification tier (`public`, `internal`, `restricted`). When a regular employee (`internal` role) asks *"What is the acquisition price for Project Nebula?"*, their role is propagated directly into the search index filter. Restricted M&A and executive compensation documents are filtered out *before* the AI model ever sees them, preventing accidental disclosure. Only an authorized executive/legal caller (`restricted` role) can retrieve those documents.
- **In IT/CRM Operations (Action-Taking):** When a Tier-1 support rep (`support_tier1`) asks the AI to reset an employee's hardware MFA key or issue a `\$1,200` refund, their role is propagated into the real-time Pre-Action Gate—immediately halting the action and routing it to an authorized IT Admin (`it_admin`) or Finance approver.

> **Current Security Status (Phase 3.5 Hardening):** Downstream RBAC filtering inside the RAG retriever and Pre-Action Gate is implemented and tested, **but the current prototype FastAPI gateway still accepts caller-supplied roles from request bodies/headers**. Extracting identity exclusively from cryptographically verified bearer tokens (and blocking role spoofing) is tracked as a failing Wave 0 test and fixed in **Phase 3.5 Wave 1** ([PHASE3_5_HARDENING.md](PHASE3_5_HARDENING.md)).
