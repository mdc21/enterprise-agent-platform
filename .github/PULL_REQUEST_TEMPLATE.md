## Summary

<!-- Describe what changed and why. Link relevant Acceptance Test IDs (e.g., T35-1-1, T4-D2-1). -->

## Automated Checks

- [ ] `.venv/bin/ruff check packages agents interface scripts tests` passes
- [ ] `.venv/bin/pytest -q` passes (including `tests/test_acceptance_matrix.py` and `tests/test_framework_isolation.py`)
- [ ] Protected-file changes reviewed by `@CODEOWNERS` when touching `policy/`, `auth.py`, `statistical_gate.py`, or `version_registry.py`

## Manual Acceptance Sign-Offs (`[M]`)

Check only the items applicable to this PR and include evidence/links:

- [ ] **T35-0.1-3** Secret rotation checklist verified (legacy Gemini/Groq keys revoked; active keys stored only in secret manager)
- [ ] **T35-0.2-2** [docs/CLAIMS_REGISTER.md](docs/CLAIMS_REGISTER.md) reviewed: every claim is backed by a test ID or explicitly qualified
- [ ] **T35-0.3-3** Regression tests assert target security/fail-closed behavior (`401`, `403`, `422`, blocked, or visibly degraded)
- [ ] **T4-C1-1** [docs/ADR_001_JOB_QUEUE.md](docs/ADR_001_JOB_QUEUE.md) (Postgres queue vs Redis/ARQ + rollback plan) reviewed and approved
- [ ] **T4-C3-3** [docs/REDACTION_JUDGE_IMPACT.md](docs/REDACTION_JUDGE_IMPACT.md) raw-vs-redacted judge agreement metrics recorded
