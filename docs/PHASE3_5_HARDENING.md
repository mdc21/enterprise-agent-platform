# Phase 3.5 Hardening Plan: Six Architectural Corrections & Waves

> **Why Phase 3.5 Comes Before Phase 4:** Before adding FinOps, LangGraph connectors, or on-premises production infrastructure, six foundational security and evaluation-integrity defects must be fixed at the architecture level.

---

## Six Settled Design Corrections

1. **Identity comes only from a verified token.**
   - User IDs, RBAC roles, and reviewer IDs are **never** accepted from a JSON request body or bare `X-User-*` HTTP headers. They must be extracted exclusively from a cryptographically verified bearer token (JWT/HMAC/OIDC).
   - Callers cannot disable quality gates (`gated: false` bypass removed from API), specify arbitrary filesystem write paths (`target_jsonl` allowlisted/controlled server-side), or traverse version paths (`version` strictly validated against `^v[0-9]+$` or active alias).
2. **Policy and evaluator config are not part of the artifact being optimized.**
   - Split every agent's configuration into **tunable files** (`prompts/`, `few_shots.json`, `domain_config.yaml`, tool descriptions) and **protected files** (RBAC roles, policy limits, verifier definitions/weights/floors, gate thresholds, datasets).
   - The Fixer may touch **only** tunable files. The Promotion Gate always scores **both** baseline and candidate arms with the baseline's protected files (preventing a candidate from grading itself with its own `verifiers.yaml`).
3. **Fail closed by default.**
   - Blocking verifier errors or timeouts fail **closed** by default. Any degraded-assurance fallback (such as falling back to deterministic checks during a judge outage) must be explicitly configured per verifier (`fail_mode`) and recorded prominently as `degraded_assurance` on the trace and evaluation record.
4. **Versions are immutable, and candidates are not versions.**
   - Fixer runs write unpromoted candidates to an isolated `candidates/<run_id>/` directory—never directly into `versions/vN/`.
   - Production runtime resolves the live version through an explicit active alias (`ACTIVE` pointer / registry entry) that only the control plane can advance after promotion.
5. **Retries are side-effect safe.**
   - A Hook 2 Pre-Delivery revision retry must **never** re-execute a mutating tool call that already succeeded in an earlier attempt (enforced via an idempotency / committed side-effect ledger or response-only revision once mutations commit).
6. **Promotion verdicts have three outcomes: `promote`, `reject`, or `inconclusive`.**
   - A noisy, high-variance, small-sample, or verifier-errored benchmark run must return `inconclusive` rather than being forced into binary pass or fail.

---

## Wave Execution Plan

| Wave | Scope | Exit Criteria |
|---|---|---|
| **Wave 0** *(Current)* | Secret/archive hygiene (`.gitattributes`, `.gitleaks.toml`, `.pre-commit-config.yaml`, `MANIFEST.in`), honest documentation audit, 5 failing security tests first (red phase), AST framework-isolation test, Minimal CI (`.github/workflows/ci.yml`). | No secrets in distributables; docs match as-built reality; all 5 security tests exist and fail red (`--runxfail`); CI passes green on every PR. |
| **Wave 1** | Verified token authentication & RBAC identity extraction; remove `gated: false`, arbitrary `target_jsonl` write, and version path traversal; fail-closed `VerifierEngine` with explicit per-verifier `fail_mode` + `degraded_assurance` telemetry. | All 5 Wave 0 security tests turn permanently **PASSED** (remove `xfail`). |
| **Wave 2** | Split tunable vs. protected bundle layout; immutable `versions/` + `candidates/<run_id>/` + control-plane `ACTIVE` alias; score both arms with protected baseline evaluators. | Fixer cannot touch protected files; rejected candidates never appear in `versions/`. |
| **Wave 3** | Side-effect-safe retry ledger (prevent double-refund/double-mutation on Hook 2 retry) + 3-state Promotion Verdict (`promote`, `reject`, `inconclusive`) + cryptographic hash-chaining on `audit_trail.jsonl`. | Retry double-mutation tests pass; noisy/errored runs return `inconclusive`; audit chain verification passes. |
