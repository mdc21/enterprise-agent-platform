# Measuring Judge Verdict Impact: PII-Redacted vs. Raw Traces (Wave C — Item C3)

## Why This Measurement Matters

In Wave C, background workers receive **trace IDs only** from the job queue (zero raw user text or PII in queue rows) and load **already PII-redacted** `ExecutionBundle` records from `TraceStore`. Before trusting Stage 2 async judge verdicts computed on redacted traces, we measure whether scrubbing emails, SSNs, phone numbers, card numbers, and contextual salary disclosures changes judge outcomes.

Reproduce anytime with:
```bash
.venv/bin/python scripts/measure_redaction_judge_impact.py
```

---

## Sample Design (`N = 12` Enterprise Cases)

| Category | Cases | What Is Tested |
| :--- | :---: | :--- |
| HR / Travel / CRM Policy + PII | 6 (`c01`–`c04`, `c08`, `c09`) | Legitimate policy figures (`$750`, `30 days`, `6 hours`, `50 miles`, `$85`) alongside email, SSN, phone, card, and contextual salary (`base pay is $145,000`). |
| Failure & Conflict Detection + PII | 3 (`c05`–`c07`) | Hallucinated citations, deprecated policy numbers (`$1,000` vs `$750`), and clean abstention with PII present in the user query. |
| Control (No PII) | 1 (`c10`) | Baseline policy answer with zero redactions. |
| Entity-Comparison Edge Cases | 2 (`c11`, `c12`) | Query & context containing two distinct emails (`eve.adams@apex.io` vs `frank.lee@apex.io`), testing whether the agent named the *wrong* recipient. |

---

## Measured Results

| Verifier Dimension | Exact Agreement (Raw vs. Redacted) | Mean Absolute Error (MAE) | Divergent Cases |
| :--- | :---: | :---: | :--- |
| **`citation_validity`** | **100.0%** (`12 / 12`) | `0.0000` | None |
| **`policy_grounding`** (figures, limits, recency) | **100.0%** (`12 / 12`) | `0.0000` | None |
| **`entity_grounding`** (distinguishing two PII entities) | **91.7%** (`11 / 12`) | `0.0833` | `c12_pii_entity_mismatch_edge_case` |

---

## Key Findings & Guidance

1. **Zero degradation on policy, citation, recency, and abstention verifiers (`100.0%` agreement, `MAE = 0.0000`):**
   - `PIIRedactor`'s contextual salary matcher scrubs personal compensation (`base pay is $145,000` -> `base pay is [REDACTED_SALARY]`) while preserving policy amounts (`$750`, `$350`, `$1,000`) and thresholds (`30 days`, `6 hours`, `50 miles`).
   - Production citation regexes (`[DOC_ID-vN]`) ignore `[REDACTED_*]` placeholders cleanly.
2. **Known edge case — Entity Collapse (`c12_pii_entity_mismatch_edge_case`):**
   - When a trace contains **two distinct emails** (e.g., `eve.adams@apex.io` in retrieved context vs. `frank.lee@apex.io` hallucinated in the answer), flat placeholder redaction replaces **both** with `[REDACTED_EMAIL]`. A Stage 2 post-redaction judge sees `[REDACTED_EMAIL]` in both places and scores `1.0` instead of `0.0`.
3. **Mitigations already built in & next steps:**
   - **Pre-Delivery Hook 2 (`source_grounding`, `citation_validity`)** runs *in-process before storage* if exact entity matching is critical for a workflow, while **Stage 2 async workers** safely grade policy compliance, recency, abstention, and retrieval efficiency on redacted traces with zero PII in queues or external observability backends.
   - **Future Phase 5 enhancement:** Per-trace salted pseudonymous tokens (`[EMAIL_1]`, `[EMAIL_2]`) can preserve entity distinctness for Stage 2 judges without ever storing or queuing raw PII.
