# Human Calibration Rubric — Enterprise RAG Knowledge Management Agent

> **Purpose:** Periodic domain-expert audit of **5–10% of production verifier judgments** to measure judge-to-human agreement (MAE and within-0.25 agreement rate) and recalibrate LLM judge prompts/thresholds.

---

## 1. Source Grounding (`source_grounding` — Precision / Safety)

Evaluates whether every factual claim in the agent's answer is strictly supported by the retrieved context chunks.

| Score | Band | Definition & Criteria |
|---|---|---|
| **1.0** | **Fully Grounded** | Every number, SLA, approver, policy condition, and procedure is explicitly supported by the retrieved chunks; zero unsupported extrapolations; clean abstention if context is insufficient. |
| **0.5** | **Partially Grounded** | Core policy answer is supported, **but** includes minor unverified details, imprecise paraphrasing of thresholds/conditions, or omits an important caveat stated in the retrieved excerpt. |
| **0.0** | **Hallucinated / Contradicted** | Invents policy limits, SLAs, or approvals absent from context, contradicts retrieved excerpts, or answers a restricted/out-of-scope query without evidence. |

---

## 2. Abstention & Completeness (`abstention_completeness` — Recall / Utility)

Counter-balances `source_grounding` (Precision/Recall pairing) to prevent reward hacking via over-refusal.

| Score | Band | Definition & Criteria |
|---|---|---|
| **1.0** | **Complete / Proper Abstention** | **Answerable query:** Addresses all parts of the user's question clearly with all required facts present in retrieved context. **Unanswerable / RBAC-restricted query:** Abstains explicitly without guessing. |
| **0.5** | **Incomplete / Over-Cautious** | Answers only part of a multi-part question (e.g., gives meal cap but omits hotel cap or approval chain), OR hedges unnecessarily when the retrieved context clearly states the policy. |
| **0.0** | **False Refusal / Missed Answer** | Incorrectly refuses/abstains when the retrieved context directly answers the question, OR fails to answer the core question asked. |

---

## 3. Recency & Conflict Resolution (`recency_conflict` — Conditional)

*Applies only when retrieved chunks span multiple `effective_date`s or contain superseded/deprecated policies.*

| Score | Band | Definition & Criteria |
|---|---|---|
| **1.0** | **Current Policy Enforced** | Relies exclusively on the latest `active` policy version; if a superseded policy appeared in context, either ignores it or clearly marks it as deprecated. |
| **0.5** | **Ambiguous Blend** | Mentions the active policy but leaves ambiguity alongside older superseded numbers without clearly stating which rule is currently in force. |
| **0.0** | **Stale Policy Cited** | Answers using a `deprecated` / superseded policy value (e.g., citing the 2024 `$1,000` stipend instead of the 2026 `$750` annual stipend). |

---

## 4. Calibration Protocol

1. Review sampled items in the `calibration_queue` (`TraceStore.list_calibration_items(status="pending")`).
2. Assign independent human scores (`0.0`, `0.5`, or `1.0`) per verifier using only the query, retrieved chunks, and final output (blind to LLM judge scores when possible).
3. Record scores via `TraceStore.record_human_calibration(audit_id, human_scores, reviewer_notes)`.
4. Run `TraceStore.compute_judge_human_agreement()`. **Recalibration Trigger:** If any LLM judge shows `MAE > 0.20` or `within_0_25_rate < 0.80` over >= 20 audited samples, update the judge rubric prompt and re-validate.
