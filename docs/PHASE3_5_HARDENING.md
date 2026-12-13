# Phase 3.5 Hardening Plan: Six Architectural Corrections & Waves (COMPLETED)

> **Status:** **COMPLETE (Waves 0–3 implemented and verified — 56/56 `pytest` passed, 0 `ruff` errors).** All Phase 3.5 exit criteria are satisfied and ready for Phase 4.

---

## Six Settled Design Corrections (All Implemented)

1. **Identity comes only from a verified token.**
   - User IDs, RBAC roles, and reviewer IDs are extracted exclusively from cryptographically verified JWT/OIDC bearer tokens (`packages/eval_framework/auth.py`). Request bodies use `ConfigDict(extra="forbid")` and bare `X-User-*` headers are ignored.
   - Removed client-controlled `gated: false` bypass and arbitrary `target_jsonl` filesystem writes. Version identifiers strictly match `active` or `^v\d+$`.
2. **Policy and evaluator config are not part of the artifact being optimized.**
   - Every agent bundle is split into **tunable files** (`manifest.yaml`, `prompts/`, `few_shots.json`, `domain_config.yaml`) and **protected files** (`policy/verifiers.yaml`, `policy/tool_policy.yaml`, `policy/gate_policy.yaml`).
   - Every evaluation and report stamps the SHA-256 `evaluator_digest`. Both baseline and candidate arms are scored using the baseline's protected files; any tampering mismatch is rejected with `tampering_detected=True` (and HTTP 409 on override).
3. **Fail closed by default.**
   - `VerifierSpec` supports `on_error` / `on_timeout` (`fail_closed`, `degrade`, `fail_open`) defaulting to `fail_closed`. Pre-Action verifiers are unconditionally fail-closed.
   - Errored verifiers are never silently skipped (`assurance_level` records `"failed_closed"` or `"degraded"`). Per-provider circuit breakers (`ProviderCircuitBreaker`) protect against cascading outages. Offline errored verifiers invalidate the trial.
4. **Versions are immutable, and candidates are not versions.**
   - Fixer runs write exclusively to `candidates/<run_id>/`, never directly to `versions/`.
   - Runtime resolves versions via `<agent_dir>/active.yaml` managed by `VersionRegistry`, with full history and single-alias auditable rollback.
5. **Retries are side-effect safe.**
   - Hook 2 retries are permitted only while zero mutating tool calls have committed; post-mutation failures fail closed without re-executing mutations.
   - Deterministic `idempotency_key = SHA256(trace_id, tool_name, canonical_args)` is enforced by tools, adapters, and the HITL approval queue (`approvals` table with four-eyes separation).
6. **Promotion verdicts have three outcomes: `promote`, `reject`, or `inconclusive`.**
   - `statistical_gate.py` computes per-task paired bootstrap 90% CIs, A/A noise floors (`max(gain, k × noise)`), relative regressions across all verifier modes, interleaved A/B trials, activation-rate shift flags, and exits `0` (`promote`), `2` (`reject`), or `3` (`inconclusive`).

---

## Wave Completion Matrix

| Wave | Scope | Status & Evidence |
|---|---|---|
| **Wave 0** | Secret/archive hygiene (`.gitattributes`, `.gitleaks.toml`, `.pre-commit-config.yaml`, `MANIFEST.in`), honest docs, 5 red security tests, AST framework-isolation guard, GitHub Actions CI. | **Done** (`3a56895`) |
| **Wave 1** | Verified JWT/OIDC auth & API lockdown, fail-closed semantics + provider circuit breaker, structural Hook 1 (`gate.wrap_tools` + structured `reason_code`), HITL `approvals` queue with four-eyes + exactly-once execution, side-effect-safe Hook 2 retries + idempotency keys. | **Done** (`2d5b67e`, `tests/test_security_wave0_red.py` + `tests/test_wave1_trust_safety.py`) |
| **Wave 2** | Immutable `VersionRegistry` (`candidates/<run_id>/`, `active.yaml`, rollback), protected `policy/` split & tampering guard, Statistical Gate v2 (paired bootstrap 90% CI, A/A noise floor, interleaved A/B, 3-outcome verdicts & exit codes `0/2/3`), expanded stable-hash datasets (RAG: 96 train / 29 val; IT/CRM: 34 train / 18 val; `power: adequate`), regression promotion to `val.jsonl`. | **Done** (`b907157`, `tests/test_wave2_promotion_integrity.py`) |
| **Wave 3** | LLM retry with backoff + jitter honoring `Retry-After`, per-trial error isolation, bounded concurrency & checkpoint/resume, SQLite WAL + `busy_timeout` + off-loop async I/O + locked JSONL append, `await_async_grading=False` default + bounded Stage 2 concurrency & shutdown drain; SHA-256 hash-chained `audit_events` + SQLite `BEFORE UPDATE/DELETE` triggers + `trace_revisions` + `verify-audit-chain` CLI + full provenance (`bundle_digest`, `evaluator_digest`, `judge_models`, `judge_prompt_hash`, `dataset_hash`, `git_sha`); ternary calibration validation + append-only double-scoring + explanation PII redaction + reviewed regression promotion + Fixer untrusted-data delimiters, protected prompt sections & human review on prompt patches; standalone `packages/eval_framework/pyproject.toml` (zero `chromadb`) + bundle-level fallback messages. | **Done** (`tests/test_wave3_hardening.py`) |

---

## Phase 3.5 Exit Criteria Verification

| Exit Criterion | Verification |
|---|---|
| All Wave 0 security tests pass | **PASS** — `tests/test_security_wave0_red.py` (5/5 green) |
| Forced judge outage never produces a silent pass | **PASS** — fail-closed default + `assurance_level="failed_closed"` / `"degraded"` + circuit breaker |
| No mutating call can run without the gate, and Hook 2 retry never double-executes | **PASS** — structural `gate.wrap_tools()`, HITL four-eyes queue, and post-mutation retry block |
| Gate returns 3-outcome verdicts with 90% CIs, and A/A promotion rate is near zero | **PASS** — `test_statistical_gate_v2_three_outcomes_*` and `test_aa_false_promotion_rate_near_zero` (`<= 5%`) |
| `versions/` is untouched by rejected runs, and rollback works | **PASS** — `test_rejected_fixer_run_leaves_versions_dir_untouched` & `test_version_registry_promote_rollback_*` |
| Audit chain verifies, and every report carries artifact & evaluator digests | **PASS** — `eval-framework verify-audit-chain`, SQLite triggers, and provenance checks |
| Docs match the code | **PASS** — `PHASE3_5_HARDENING.md`, `IMPLEMENTATION_SUMMARY.md`, and `TECHNICAL_DESIGN.md` updated |
