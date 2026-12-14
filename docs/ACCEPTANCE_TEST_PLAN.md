# Acceptance Test Plan: Phase 3.5 and Phase 4

> **Companion to:** [PHASE3_5_HARDENING.md](PHASE3_5_HARDENING.md), [PHASE4_ROADMAP.md](PHASE4_ROADMAP.md), [FUNCTIONAL_SPEC.md](FUNCTIONAL_SPEC.md), and [TECHNICAL_DESIGN.md](TECHNICAL_DESIGN.md)
> **Total Acceptance Tests:** **221** (`104` Phase 3.5 + `117` Phase 4)

---

## 1. How to Use This Plan

- Every plan item has a short ID (`T35-<item>-<n>` for Phase 3.5, `T4-<item>-<n>` for Phase 4). An item is done only when all automated tests pass in CI and are linked via `@pytest.mark.acceptance("<ID>")`.
- Tests tagged `[M]` are manual reviews requiring a recorded sign-off in `.github/PULL_REQUEST_TEMPLATE.md` (and verified by the test matrix checker / docs lint).
- Numbers in brackets (`[5]`, `[30]`, `[15]`, `[5%]`, `[50 ms]`, etc.) are baseline defaults defined in configuration (`GatePolicyConfig`, `CircuitBreakerConfig`, `BenchmarkConfig`, or test config)—never hardcoded magic numbers—and tuned after A/A runs.
- Regression replays reproduce historical defects found in earlier builds (e.g., the 12 stored evaluations with verifier errors that silently passed blocking).

---

## 2. Conventions & Shared Test Infrastructure

- **Type tags:** `[U]` unit, `[I]` integration, `[E]` end-to-end, `[S]` security, `[C]` CI or workflow, `[P]` performance or load, `[M]` manual review.
- **Rules:**
  - Every test carries `@pytest.mark.acceptance("<ID>")`. A meta-test (`tests/test_acceptance_matrix.py`) fails if any plan ID has 0 tests, >1 test, or any `skip` marker.
  - Defects discovered in review are committed first as `@pytest.mark.xfail(strict=True)` before the fix lands, and removed once fixed.
  - No acceptance test may call a live LLM provider (live runs belong strictly to nightly/manual `T2`).
  - Time, sampling, and trial ordering use `FakeClock` or `SeededRng`.

### Shared Fixtures (`tests/fixtures/`)

| Fixture | Purpose |
|---|---|
| `FakeIdP` | Issues signed test JWTs with chosen roles, expiry, issuer, audience, and algorithm (`HS256` / `none`). |
| `ScriptedGateway` | Deterministic LLM responses keyed by prompt pattern/matcher, replacing ad-hoc mock handlers. |
| `FaultInjectingGateway` | Wraps any gateway and injects `404`, `429` (with `Retry-After`), timeouts, and malformed JSON on a deterministic schedule. |
| `CassetteGateway` | Replays recorded LLM responses keyed by `(model, prompt_hash)`; a cache miss fails the test explicitly. |
| `FakeClock` | Deterministic clock controlling backoff, approval expiry, retention purges, and circuit-breaker cooldowns. |
| `StatefulMockCRM` | Persistent CRM mock enforcing idempotency keys across attempts and counting real side effects. |
| `SanitizedStoreFixture` | Canonical fixture of sanitized traces, 12 historical error-passed evaluations, and hash-chained audit events. |
| `AuditChainVerifier` | Independent test-side helper recomputing audit sequence contiguity and SHA-256 links without production code. |
| `SeededRng` | Fixed-seed RNG for sampling, bootstrap resampling, and interleaved A/B ordering. |

---

## Phase 3.5, Wave 0: Immediate Hygiene (`11` tests)

### `3.5-0.1` Secrets and archive hygiene
- **T35-0.1-1 [C]** Given a commit containing a string matching a Gemini (`AIza...`) or Groq (`gsk_...`) key pattern, when the secret-scan job runs, then the job fails and names the file and line.
- **T35-0.1-2 [C]** Given the release or archive build, when the archive listing is inspected, then it contains no `.env`, `.DS_Store`, `*.egg-info`, `.eval_store/`, or `.chroma_db/` entries.
- **T35-0.1-3 [M]** Given the rotation checklist, when old Gemini and Groq keys are tried, both are rejected by providers and new keys exist only in the secret manager; sign-off recorded in PR.

### `3.5-0.2` Honest documentation
- **T35-0.2-1 [C]** Given the docs lint, when `README.md` or `docs/` contain `"tamper-evident"`, `"zero latency impact"`, `"proven promotion"`, or `"RBAC propagation"` without a link to a passing test ID, then the lint fails.
- **T35-0.2-2 [M]** Given the [Claims Register](CLAIMS_REGISTER.md) (one row per claim with a test ID or qualification), when reviewed, every claim is backed by a test ID or reworded, and reviewer signs off.

### `3.5-0.3` Failing tests first
- **T35-0.3-1 [S]** Five security regression tests exist (role spoofing, arbitrary target path, `gated: false` bypass, version path traversal, fail-open on verifier error), verified initially via `xfail(strict=True)` discipline.
- **T35-0.3-2 [C]** Given a strict `xfail` test that passes once fixed, pytest fails the run until the `xfail` marker is removed.
- **T35-0.3-3 [M]** Each test asserts target security behavior (`401`, `403`, `422`, blocked, or visibly degraded) rather than legacy behavior; reviewer signs off.

### `3.5-0.4` Minimal CI
- **T35-0.4-1 [C]** Given a PR with a `ruff` violation, then the CI check fails.
- **T35-0.4-2 [C]** Given a PR importing `agents` or `interface` inside `packages/eval_framework`, then the isolation test fails.
- **T35-0.4-3 [C]** Given a failing check, branch protection prevents merge (workflow/settings verified).

---

## Phase 3.5, Wave 1: Trust and Safety (`35` tests)

### `3.5-1` Authentication and API lockdown
- **T35-1-1 [S]** Unauthenticated call to any `/api/*` route other than `/api/health` returns `401`.
- **T35-1-2 [S]** Expired, wrongly signed, wrong-audience, or `alg=none` JWTs are all rejected with `401`.
- **T35-1-3 [S]** `support_tier1` token + request body containing `roles` or `user_id` is rejected with `422`; effective roles come exclusively from token claims.
- **T35-1-4 [S]** `support_tier1` token requesting MFA reset or over-limit refund is blocked end-to-end by Hook 1.
- **T35-1-5 [S]** In production mode, `gated: false` in request body returns `422`. Ungated execution is allowed only when `PLATFORM_ENV=dev` and `PLATFORM_ALLOW_UNGATED=1`.
- **T35-1-6 [S]** Version values `../x`, `/tmp/x`, `v1/../v2`, `V1`, `v1.0` return `422`; `v12` is accepted.
- **T35-1-7 [S]** `target_jsonl` on `/api/regressions/{id}/promote` is rejected (`422`), and server writes only under `agents/<agent_id>/datasets/`.
- **T35-1-8 [S]** Non-`reviewer` token returns `403` on calibration review; non-`admin` token returns `403` on audit events, regression promotion, and active-version changes.
- **T35-1-9 [I]** Every mutating endpoint writes one audit event recording `actor` from token; meta-test enumerates all mutating routes.
- **T35-1-10 [S]** Unauthenticated `GET /api/health` returns status only, with no trace, regression, approval, or calibration counts.

### `3.5-2` Fail-closed verifier semantics
- **T35-2-1 [U]** `VerifierSpec(on_error="fail_closed")` whose verifier raises in `pre_delivery` is not marked skipped: `passed=False`, `passed_all_blocking=False`.
- **T35-2-2 [I]** Judge HTTP 404 with `on_error="fail_closed"` returns safe fallback and `assurance_level="degraded"` (or `"failed_closed"` alert recorded on trace).
- **T35-2-3 [I]** `on_error="degrade"` delivers output with `assurance_level="degraded"`, increments degraded counter, never full assurance.
- **T35-2-4 [U]** Pre-action verifier configured with `fail_open` fails bundle validation at load time, and any pre-action error blocks execution.
- **T35-2-5 [U]** Blocking judge exceeding timeout honors `on_timeout` identically to `on_error` and emits a `verifier_timeout` audit event.
- **T35-2-6 [U]** `[5]` consecutive failures inside window (`FakeClock`) opens `ProviderCircuitBreaker` and short-circuits calls; after cooldown, 1 half-open probe is permitted and success closes breaker.
- **T35-2-7 [I]** Offline verifier error marks trial invalid, excludes it from numerator/denominator cleanly without shrinking denominator, reports `invalid_trial_count`, and makes run `inconclusive` above threshold.
- **T35-2-8 [I]** Regression replay of 12 historical error-passed evaluations ends with zero passing blocking at full assurance.

### `3.5-3` Structural Hook 1
- **T35-3-1 [I]** Calling a `gate.wrap_tools(tools, bundle)`-wrapped mutating tool with violating args directly without explicit gate calls is blocked; spy confirms underlying callable ran 0 times.
- **T35-3-2 [U]** In production mode, constructing `ITCRMAgent` without `online_gate` raises. Only explicit offline mode may omit the gate.
- **T35-3-3 [U]** RBAC denial carries `reason_code="RBAC_DENIED"`; rewriting explanation text does not change self-correct vs HITL routing.
- **T35-3-4 [U]** Unknown tool name defaults to `mutating=True`, `risk_tier="high"`, `allowed_roles=["admin"]`.
- **T35-3-5 [I]** Protected tool policy (`policy/tool_policy.yaml`) rejects Fixer patches targeting tool risk levels or required roles.
- **T35-3-6 [S]** Static AST/code check across `agents/` verifies no production path hands unwrapped raw tool callables to an agent.

### `3.5-4` HITL as a durable record
- **T35-4-1 [I]** `$1,200` refund by `support_tier2` creates `approvals` row (`status="pending"`, `tool_name`, `arguments_digest`, `requester_id`, `expires_at`) with CRM state unchanged.
- **T35-4-2 [S]** Requester attempting to approve own pending approval returns `403` (four-eyes).
- **T35-4-3 [I]** Authorized approver executes refund once and writes audit event with `actor=approver`.
- **T35-4-4 [I]** Two concurrent approvals on same row result in one `200`/success, one `409`, and refund count `1`.
- **T35-4-5 [I]** Past expiry (`FakeClock`) marks row `expired` and blocks execution; rejection stores reason and executes nothing.
- **T35-4-6 [S]** Approver lacking required `approver_roles` for that tool receives `403`.

### `3.5-5` Side-effect-safe retries
- **T35-5-1 [I]** Refund succeeds then Hook 2 fails attempt 0 -> no retry runs (fallback/escalation), refund count remains `1`.
- **T35-5-2 [I]** Read-only tool calls before Hook 2 failure permit retry.
- **T35-5-3 [I]** Duplicate idempotency key on `StatefulMockCRM` returns cached response with zero second refund.
- **T35-5-4 [U]** Deterministic `derive_idempotency_key` yields identical digest for identical `(trace_id, tool, args)` and distinct digest on any arg change.
- **T35-5-5 [I]** Reusing same `StatefulMockCRM` adapter instance across attempts detects double execution if idempotency were missing.

---

## Phase 3.5, Wave 2: Promotion Integrity (`25` tests)

### `3.5-6` Candidate and version separation
- **T35-6-1 [I]** Rejected fixer run leaves `versions/` directory hash identical; candidate & report live in `candidates/<run_id>/`.
- **T35-6-2 [I]** Consecutive runs create distinct `candidates/<run_id>/` directories without overwriting.
- **T35-6-3 [S]** `active.yaml -> v1` resolves omitted version to `v1` and rejects candidate paths or run IDs.
- **T35-6-4 [I]** Approved promotion copies candidate into `versions/v2` with matching digest, updates `active.yaml`, and appends history.
- **T35-6-5 [I]** Rollback restores previous version in one atomic operation, audits the event, and switches next runtime call.
- **T35-6-6 [U]** Modifying one byte in immutable `versions/vN` fails digest manifest verification at load time and CI.

### `3.5-7` Protected policy and evaluator split
- **T35-7-1 [I]** Candidate modifying a verifier floor returns `reject` with `protected_file_modified`.
- **T35-7-2 [I]** Both A/B arms are scored with baseline protected files; candidate `verifiers.yaml` weight edits do not change its score.
- **T35-7-3 [U]** Parametrized Fixer patch test over every protected path raises `PatchValidationError`.
- **T35-7-4 [U]** Every bundle file must be classified as `tunable` or `protected`; unclassified files raise load error.

### `3.5-8` Statistical gate v2
- **T35-8-1 [U]** 1,000 seeded A/A simulations with noise and zero true delta yield false-promotion rate `<= 5%` (+ statistical margin).
- **T35-8-2 [U]** Simulated `+0.10` true delta at `[30]` tasks achieves power `>= 80%`.
- **T35-8-3 [U]** Parametrized test covering every row of the verdict decision table.
- **T35-8-4 [U]** Overall mean improves while async verifier regresses beyond tolerance -> `reject` with `verifier_regression:<id>`.
- **T35-8-5 [I]** Invalid-trial rate above limit -> `inconclusive` verdict and CLI exit code `3`.
- **T35-8-6 [I]** Below minimum task count -> report shows `insufficient_power`, requires override (actor + reason), exits `3` without override.
- **T35-8-7 [I]** Stored A/A noise estimate sets `effective_min_gain = max(configured_gain, k * noise)` and both appear in report.
- **T35-8-8 [U]** Fixed seed interleaves baseline & candidate trials reproducibly and alternates arms.
- **T35-8-9 [U]** Verifier activation rate shift `> 10` percentage points flags `composition_shift` and reports fixed-set reward.
- **T35-8-10 [C]** Verdicts map to CLI exit codes `0` (`promote`), `2` (`reject`), `3` (`inconclusive`).

### `3.5-9` Validation set growth
- **T35-9-1 [U]** Stable-hash split matches golden vector across platforms; 1,000 synthetic IDs yield `70% ± 3%` train share.
- **T35-9-2 [I]** Dataset size below target reports `power: insufficient`; at/above target (`[30]` RAG, `[15]` CRM) reports `adequate`.
- **T35-9-3 [I]** Regression candidate promoted to `val.jsonl` never leaks validation task IDs or query text into Fixer prompt payload.
- **T35-9-4 [C]** Zero normalized query overlap between `train.jsonl` and `val.jsonl` in any dataset.
- **T35-9-5 [U]** Modifying `val.jsonl` changes `dataset_hash` and invalidates cached baseline lookup.

---

## Phase 3.5, Wave 3: Hardening (`26` tests)

### `3.5-10` Resilience
- **T35-10-1 [U]** Gateway returning `429` (`Retry-After: 1`) twice then `200` (`FakeClock`) waits >= stated delay, takes 3 attempts, bounds jitter, and raises typed error when exhausted.
- **T35-10-2 [I]** Single exhausted-retry trial is marked error and benchmark completes with error count without aborting.
- **T35-10-3 [I]** Concurrency `[4]` caps in-flight trials at 4 and matches sequential seeded output.
- **T35-10-4 [I]** Interrupted run stopped after `[5]` trials and resumed under same run ID executes only remaining trials and matches uninterrupted report.
- **T35-10-5 [P]** Store write sleeping `[200 ms]` keeps concurrent route p95 `< [50 ms]` (off-loop I/O).
- **T35-10-6 [I]** `[50]` concurrent trace saves & audit appends lose zero lines, parse cleanly, and maintain contiguous `seq`.
- **T35-10-7 [I]** Stage 2 judge delayed 2s keeps default API response `< [500 ms]` and drains in-flight tasks cleanly on shutdown.
- **T35-10-8 [P]** `[100]` simultaneous requests never exceed configured Stage 2 concurrency cap.

### `3.5-11` Audit integrity and provenance
- **T35-11-1 [U]** Hash chain verifies over `N` events; mutating 1 byte in a middle event fails verification reporting first bad `seq`.
- **T35-11-2 [U]** Deleting or swapping middle audit rows fails `AuditChainVerifier` on sequence gap or hash mismatch.
- **T35-11-3 [I]** Direct SQL `UPDATE` or `DELETE` on `audit_events` fails via DB trigger.
- **T35-11-4 [I]** Saving the same `trace_id` twice creates revision `2` while keeping revision `1` retrievable.
- **T35-11-5 [I]** Evaluation & fixer report include `bundle_digest`, `evaluator_digest`, `judge_models`, `judge_prompt_hash`, `dataset_hash`, and `git_sha` (`null` outside git repo).
- **T35-11-6 [U]** Identical bundle contents in different traversal order or CRLF line endings yield identical digest.

### `3.5-12` Calibration integrity and poisoning guards
- **T35-12-1 [S]** Calibration review takes `reviewer_id` from token; extra `reviewer_id` in body is rejected (`422`) or ignored.
- **T35-12-2 [S]** Non-ternary score or unknown `verifier_id` returns `422`.
- **T35-12-3 [I]** Two reviewers scoring same item both persist; same reviewer scoring same item twice returns `409` or appends new version without overwriting first.
- **T35-12-4 [I]** Seeded PII (`email`, `SSN`) in judge explanation is scrubbed in saved evaluation & calibration item.
- **T35-12-5 [I]** Promoting regression candidate without recorded review returns `409`; succeeds after review.
- **T35-12-6 [I]** Untrusted trace injection attempts stay inside delimited untrusted blocks in Fixer prompt; scripted patch to protected prompt section is rejected.
- **T35-12-7 [I]** Prompt-text patch marks candidate `needs_review` and blocks promotion/activation until reviewer approval is recorded.

### `3.5-13` Packaging
- **T35-13-1 [C]** Clean venv installing `eval-framework` imports without `chromadb`, `google-genai`, or `fastapi`.
- **T35-13-2 [C]** `eval-framework[gemini]` installs `google-genai` without platform/UI packages.
- **T35-13-3 [U]** Static AST import scan of `packages/eval_framework` permits only allow-listed third-party imports.
- **T35-13-4 [C]** Package build and `twine check` (or wheel/sdist metadata validation) pass cleanly with resolving console scripts.
- **T35-13-5 [U]** Core package contains zero domain strings; fallback message reads from bundle manifest with generic core default.

---

## Phase 3.5 Exit Criteria (`7` tests)

- **T35-X-1 [S]** All `T35-0.3` and `T35-1` security tests are green with zero `xfail`.
- **T35-X-2 [E]** Judge outage soak (`[200]` requests, `[30%]` judge failure): zero failed-blocking requests recorded as full assurance; `degraded` counter matches failures.
- **T35-X-3 [E]** Double-execution soak (`[100]` turns with random Hook 2 failures): side-effect count never exceeds 1 per idempotency key; zero raw mutating tools reachable.
- **T35-X-4 [E]** A/A run (`[200]` seeded identical comparisons): false-promotion rate `<= [5%]`.
- **T35-X-5 [E]** Rejected run leaves `versions/` untouched; promote + rollback restores previous active version.
- **T35-X-6 [E]** After soak & promotion tests, audit chain verifies end-to-end and every report has full digests.
- **T35-X-7 [C]** Docs lint is green and `docs/CLAIMS_REGISTER.md` is signed off.

---

## Phase 4, Wave A: Contracts and CI (`24` tests)

### `4-A1` Agent registry and generic API
- **T4-A1-1 [I]** Entry-point discovery loads registered agents with all required capabilities; incomplete plugin raises naming missing capability.
- **T4-A1-2 [E]** Zero-edit onboarding of an external `echo_agent` exposes `POST /api/agents/echo_agent/run`, `agentctl list`, and CI matrix without repo edits.
- **T4-A1-3 [I]** `rag-km` and `it-crm` aliases produce matching output & exit codes to `agentctl <agent>`.
- **T4-A1-4 [S]** Unknown `agent_id` returns `404` on API and exit code `4` on `agentctl`; Phase 3.5 auth/version/gate rules still apply on generic route.
- **T4-A1-5 [I]** Legacy agent routes delegate cleanly to the generic handler.

### `4-A2` Contract formalization
- **T4-A2-1 [I]** Contract kit validates `ExecutionBundle`, trajectory step kinds, and tool-call records across reference agents.
- **T4-A2-2 [U]** Async `EnvironmentAdapter` lifecycle runs `setup -> get_tools -> capture_state -> teardown` (`teardown` runs on error; `capture_state` is idempotent/side-effect-free).
- **T4-A2-3 [I]** `SyncAdapterShim` wrapping a sync adapter passes the async contract kit.
- **T4-A2-4 [P]** Async `TraceStore` contract suite keeps event-loop lag `< [50 ms]` under `[100]` concurrent SQLite writes.
- **T4-A2-5 [I]** Golden Phase 3.5 traces load unchanged under current schemas.

### `4-A3` CI promotion gate
- **T4-A3-1 [C]** Doc-only PR runs `T0` only and skips `T1`/`T2`.
- **T4-A3-2 [C]** PR modifying immutable `versions/vN/` fails `bundle-immutability`.
- **T4-A3-3 [C]** PR modifying protected files flags `requires_codeowners_review: true` backed by `.github/CODEOWNERS`.
- **T4-A3-4 [C]** Tier `T1` passes offline via `CassetteGateway` (network disabled, no live keys) and fails loudly on cassette miss.
- **T4-A3-5 [C]** `fixer/*` branch workflow posts/updates a single sticky PR comment with verdict table.
- **T4-A3-6 [C]** Verdict exit codes `0`, `2`, `3` map in workflow to `success`, `failure`, and `neutral` (`needs-human`).
- **T4-A3-7 [S]** Fork PR skips `T2` with zero secrets; workflow lint verifies `pull_request_target` never appears.
- **T4-A3-8 [C]** Sample external repo workflow calling `eval_gate_reusable.yml` receives a structured verdict.
- **T4-A3-9 [C]** T2 budget guard aborts run cleanly with `budget_exceeded` above cost cap.
- **T4-A3-10 [C]** Nightly workflow stores A/A noise estimate artifact and creates alert/issue on simulated active score drop.

### `4-A4` Packaging and schema versions
- **T4-A4-1 [C]** Built wheel quickstart (`run_async_post_grading` Level 1 shadow audit) succeeds in clean environment.
- **T4-A4-2 [U]** Older `schema_version` manifests migrate cleanly on load; unknown future major `schema_version` raises explicit error.
- **T4-A4-3 [C]** Public API surface snapshot test catches breaking signature/symbol removals without version bump.
- **T4-A4-4 [C]** Changing `schema_version` requires corresponding migration note / changelog entry (`CHANGELOG.md` / `SCHEMA_MIGRATIONS.md`).

---

## Phase 4, Wave B: Storage and Observability (`26` tests)

### `4-B1` `PostgresTraceStore`
- **T4-B1-1 [I]** Full `TraceStore` contract suite passes parametrized over both `SQLiteTraceStore` and `PostgresTraceStore`.
- **T4-B1-2 [I]** Alembic / schema migrations support fresh `upgrade head`, previous-revision upgrade, one-step downgrade, and empty autogenerate diff.
- **T4-B1-3 [S]** App DB role rejects `UPDATE`/`DELETE` on `audit_events`; concurrent `[10,000]`-event audit chain verifies (or scaled stress budget cleanly within contract).
- **T4-B1-4 [S]** Tenant isolation negative tests verify Tenant A cannot read, list, or count Tenant B traces.
- **T4-B1-5 [P]** At `[100,000]` traces (or seeded dataset benchmark), list and regression queries use indexes (`EXPLAIN` / SQL index verification) with recorded p95 baseline.
- **T4-B1-6 [I]** Store operates without `pgvector`; enabling `enable_pgvector=True` when extension is absent raises clear error.
- **T4-B1-7 [I]** Mid-transaction connection drop raises typed error and rolls back trace + evaluation atomically.

### `4-B2` Migration, retention and erasure
- **T4-B2-1 [I]** `eval-store migrate sqlite-to-postgres` migrates `SanitizedStoreFixture` with matching counts, digests, and verified chain.
- **T4-B2-2 [I]** Re-running or resuming interrupted migration is idempotent with zero duplicates.
- **T4-B2-3 [I]** Retention purge (`[30]` days offline, `[90]` days prod via `FakeClock`) deletes expired rows only, writes tombstones, and preserves chain verification.
- **T4-B2-4 [S]** Per-user GDPR erasure scrubs user text while keeping audit payload digests intact so chain verification and PII-export scan pass.

### `4-B3` Outbox
- **T4-B3-1 [E]** Stopping target store mid-`[500]`-request burst yields `0` failed turns; restarting store ships all records in per-trace order.
- **T4-B3-2 [I]** Full spool applies drop policy, increments `outbox_dropped_total`, emits alert, and bounds memory.
- **T4-B3-3 [I]** Crash/kill between spool enqueue and ship recovers item cleanly on restart.
- **T4-B3-4 [I]** Duplicate spool delivery prevents duplicate stored rows via unique key.
- **T4-B3-5 [P]** Spool enqueue added p95 latency stays `< [10 ms]`.

### `4-B4` OpenTelemetry export
- **T4-B4-1 [I]** In-memory exporter records `turn -> llm_call / tool_call / gate_hook -> verifier` span tree with `score`, `passed`, `assurance_level`, `agent.version`, `bundle.digest`.
- **T4-B4-2 [S]** Seeded PII in input, output, and tool args never appears in exported spans or events.
- **T4-B4-3 [E]** Observability OTLP receiver / Langfuse export delivers spans with verifier score attributes attached.
- **T4-B4-4 [I]** Down OTLP endpoint keeps turn latency/success unaffected, drops spans safely, and increments `otel_spans_dropped_total`.
- **T4-B4-5 [U]** Pinned semantic-convention attribute keys (`gen_ai.*`, `eval.*`) match snapshot list.
- **T4-B4-6 [I]** Degraded assurance, verifier error, and calibration drift metrics increment properly; alert rules YAML validates.

### `4-B5` Docker Compose
- **T4-B5-1 [E]** `deploy/docker-compose.yml` supports `core`, `pg`, `workers`, and `obs` profiles with healthchecks (`/api/health`) and `<= 120s` startup bounds.
- **T4-B5-2 [S]** Containers run non-root (`user:` non-zero), images are digest/version pinned (no `:latest`), and zero secrets appear in compose files.
- **T4-B5-3 [E]** `pg` profile writes gated trace to Postgres and reads back via API.
- **T4-B5-4 [E]** Compose restart preserves stored traces via persistent volumes.

---

## Phase 4, Wave C: Durable Workers (`16` tests)

### `4-C1` Queue decision
- **T4-C1-1 [M]** `docs/ADR_001_JOB_QUEUE.md` compares Redis/ARQ vs Postgres queue with decision, cost, and rollback plan; reviewer signs off.
- **T4-C1-2 [I]** `JobQueue` contract suite (enqueue, dedupe key, lease/visibility timeout, ack, nack/backoff, dead-letter, status) passes on both `InMemoryJobQueue` and `PostgresJobQueue`.

### `4-C2` Durable jobs
- **T4-C2-1 [I]** Enqueuing identical job key `[5]` times produces 1 execution & 1 evaluation via unique constraint.
- **T4-C2-2 [E]** Killed worker (`SIGKILL`/lost lease) on Stage 2 job is reclaimed after lease expiry by another worker with exactly one final evaluation.
- **T4-C2-3 [I]** Judge failing twice then succeeding executes 3 attempts on backoff (`FakeClock`); exceeding max attempts moves job to dead-letter + writes audit event.
- **T4-C2-4 [I]** Dead-lettered job replayed after fix transitions cleanly to `succeeded` with status history.
- **T4-C2-5 [E]** Resumed benchmark job after `K` trials produces report matching uninterrupted run with same seed.
- **T4-C2-6 [E]** Interrupted/resumed fixer job leaves single `candidates/<run_id>/` dir and reports phases (`train`, `patch`, `val_baseline`, `val_candidate`, `verdict`).
- **T4-C2-7 [S]** Jobs status API requires authentication, supports pagination, and reports `queued`, `running`, `succeeded`, `failed`, and `dead` states.

### `4-C3` No PII in the queue
- **T4-C3-1 [S]** Enqueued job payloads contain IDs/keys/digests only with zero raw seeded PII strings.
- **T4-C3-2 [I]** Worker loading trace uses redacted trace read path.
- **T4-C3-3 [M]** `scripts/measure_redaction_judge_impact.py` report documents raw vs redacted judge agreement (`docs/REDACTION_JUDGE_IMPACT.md`); reviewer signs off.

### `4-C4` Provider rate limits
- **T4-C4-1 [U]** `[10]` RPM limit over `[50]` calls (`FakeClock`) never exceeds 10 calls in any rolling 60s window.
- **T4-C4-2 [I]** Injected `429` burst throttles throughput via limiter without tripping circuit breaker or recording verifier errors.
- **T4-C4-3 [I]** Three shared workers respect combined bucket rate cap.
- **T4-C4-4 [U]** Separate models maintain independent token buckets.

---

## Phase 4, Wave D: Control Plane and CLI (`31` tests)

### `4-D1` Calibration workbench
- **T4-D1-1 [S]** Fetching blind calibration item hides judge scores/verdicts until reviewer submits; shows them after submit.
- **T4-D1-2 [S]** Non-ternary score returns `422` and workbench HTML renders only `0.0`, `0.5`, `1.0` choices.
- **T4-D1-3 [U]** Double-scored quadratic weighted kappa matches analytical fixture to within `1e-6`.
- **T4-D1-4 [U]** MAE + bootstrap CI match reference; `< [30]` (configurable `min_labels`) human labels displays `"insufficient labels"`.
- **T4-D1-5 [I]** Stratified + uniform sampling maintains weekly cap, separates uniform vs stratified MAE, and picks near-threshold / disagreement items.
- **T4-D1-6 [I]** Judge-human disagreement above tolerance creates `proposed` dataset candidate excluded from datasets until approved.
- **T4-D1-7 [E]** Workbench UI gating enforces `reviewer` role (`403` otherwise) and renders interactive scoring & agreement update.

### `4-D2` Calibration feeds the gate
- **T4-D2-1 [I]** Verifier with MAE CI upper bound `> tolerance` flags `judge_unverified` and sets gate verdict / status `needs_override`.
- **T4-D2-2 [I]** Fewer than `min_calibration_labels` flags verifier `judge_unverified` with reason `"insufficient labels"`.
- **T4-D2-3 [S]** Promoting with `judge_unverified` succeeds only with authorized admin override + reason across CLI, API, and UI.
- **T4-D2-4 [I]** Transitioning to `judge_unverified` emits an audit event and increments the telemetry metric.

### `4-D3` Version diff and promotion
- **T4-D3-1 [I]** Diff API returns structured hunks for `prompts`, `domain_config`, `few_shots`, and tool descriptions matching expected fixture.
- **T4-D3-2 [E]** Control plane UI displays protected files read-only with `"Unchanged"` badge (red + disabled promote button if modified).
- **T4-D3-3 [I]** UI-rendered paired deltas, intervals, and verdict match report JSON.
- **T4-D3-4 [S]** No-bypass test: every route & UI action mutating `active.yaml` or opening PR invokes gate enforcement and rejects unapproved/forged requests.
- **T4-D3-5 [S]** Approve & rollback extract `actor` from token, enforce `admin`, and emit audit events.
- **T4-D3-6 [E]** Patch -> failing trace -> verifier explanation links resolve (`200`, no `404`).

### `4-D4` HITL inbox
- **T4-D4-1 [E]** Halted refund appears in approver inbox `< [2 s]`, approval executes once, requester observes outcome, and audit trail completes.
- **T4-D4-2 [S]** Requester viewing own pending item sees disabled approve button / API returns `403`.
- **T4-D4-3 [I]** Expired or rejected approval never executes and records `hitl_approval_latency_seconds` metric.
- **T4-D4-4 [S]** Inbox filters visible items to categories covered by approver's roles.

### `4-D5` Trace viewer
- **T4-D5-1 [I]** Cursor pagination over `[10,000]` traces with concurrent inserts returns zero duplicates/skips and enforces max `limit`.
- **T4-D5-2 [I]** Filters (`assurance_level`, `has_verifier_errors`, `version`, `approval_status`) return exact expected sets.
- **T4-D5-3 [I]** Listing 50 traces executes `<= [3]` SQL statements (zero N+1 queries).
- **T4-D5-4 [P]** Health counts query uses SQL `COUNT` and meets `< [100 ms]` target.
- **T4-D5-5 [P]** Trace list endpoint p95 latency is recorded as performance baseline.

### `4-D6` CLI parity
- **T4-D6-1 [U]** `agentctl <agent> ingest|query|benchmark|fix|regressions|calibrate|promote|rollback|verify-audit --json` outputs valid JSON matching schemas.
- **T4-D6-2 [I]** Exit codes: `0` promote, `2` reject, `3` inconclusive, `4` unknown agent, `1` other error.
- **T4-D6-3 [I]** `it-crm benchmark` / `fix` output equals `agentctl it_crm_agent benchmark` / `fix`.
- **T4-D6-4 [I]** `verify-audit` exits non-zero on tampered ledger and prints first bad `seq`.
- **T4-D6-5 [S]** API-backed CLI commands read bearer token from env and exit `1` cleanly when missing/invalid.

---

## Phase 4, Wave E: Runtime Adapters (`12` tests)

### `4-E1` LangGraph helper
- **T4-E1-1 [C]** `eval_framework` imports cleanly without `langgraph` installed; static scan confirms zero `langgraph` imports in core; `eval_framework_langgraph` requires `[langgraph]`.
- **T4-E1-2 [E]** Parity: IT/CRM LangGraph adapter run under `ScriptedGateway` across `[10+]` tasks matches native tool-call records, final environment state, and verdicts.
- **T4-E1-3 [S]** `GatedToolNode` cannot be constructed without `OnlineGateMiddleware`, and blocks violating calls with zero side effects.
- **T4-E1-4 [E]** Over-limit refund triggers LangGraph interrupt + durable `approvals` row; post-approval resume (even across new `ApprovalTableCheckpointer` instance simulating restart) executes refund once.
- **T4-E1-5 [I]** Callback recorder emits contract-compliant `ExecutionBundle` with ordered trajectory including gate checks (`T4-A2-1`).
- **T4-E1-6 [I]** Fixer prompt patch takes effect on next LangGraph run; topology-key patch is rejected.
- **T4-E1-7 [I]** Retry safety tests (`T35-5-1`..`T35-5-3`) pass unchanged on LangGraph adapter.

### `4-E2` `EphemeralSandboxAdapter` (stretch)
- **T4-E2-1 [I]** State mutated in trial 0 is invisible in trial 1 after teardown/reset.
- **T4-E2-2 [I]** `[20]` trials with `[5]` failures/timeouts leak zero containers/temp dirs.
- **T4-E2-3 [S]** Sandbox enforces CPU/memory limits and disables outbound network inside container.
- **T4-E2-4 [E]** `finance_ledger_agent` passes contract kit and runs `N=3` benchmark.
- **T4-E2-5 [I]** Same seed run 3 times yields identical `capture_state` digest.

---

## Phase 4 Exit Criteria (`8` tests)

- **T4-X-1 [E]** Zero-edit onboarding (`T4-A1-2`) passes for external plugin package.
- **T4-X-2 [C]** External consumer workflow exercise invokes `.github/workflows/eval_gate_reusable.yml`.
- **T4-X-3 [E]** Chaos suite: DB outage + worker kill + OTLP outage during load yields `100%` user success, zero duplicate evals, and valid audit chain.
- **T4-X-4 [E]** `SanitizedStoreFixture` migrates and verifies; outbox soak loses zero records within spool bound.
- **T4-X-5 [S]** Queue + OTel export contain zero seeded PII outside the store.
- **T4-X-6 [E]** Calibration, version diff/promotion, HITL inbox, and no-bypass (`T4-D3-4`) pass.
- **T4-X-7 [E]** LangGraph parity test passes (`T4-E1-2`).
- **T4-X-8 [P]** `scripts/benchmark_gate_overhead.py` writes `baseline.json` with `p50`/`p95` overhead at concurrency `[1, 10, 50]`.

---

## Appendix A: Test Counts Summary

| Scope | Count |
|---|---|
| Phase 3.5, Wave 0 | 11 |
| Phase 3.5, Wave 1 | 35 |
| Phase 3.5, Wave 2 | 25 |
| Phase 3.5, Wave 3 | 26 |
| Phase 3.5, Exit Criteria | 7 |
| Phase 4, Wave A | 24 |
| Phase 4, Wave B | 26 |
| Phase 4, Wave C | 16 |
| Phase 4, Wave D | 31 |
| Phase 4, Wave E | 12 |
| Phase 4, Exit Criteria | 8 |
| **Total** | **221** |

---

## Appendix B: Configurable Plan Parameters

| Parameter | Plan Default | Where Configured |
|---|---|---|
| Acceptable A/A false-promotion rate | `5%` (`alpha=0.05`, 90% two-sided / 95% lower CI) | `GatePolicyConfig` / benchmark CLI |
| Minimum gain & noise multiple | `+0.03`, `k=2.0` (`max(gain, k * aa_noise)`) | `GatePolicyConfig` |
| Minimum task count / validation target | `[30]` (RAG), `[15]` (CRM) | `GatePolicyConfig` (`min_tasks`) |
| Circuit breaker threshold / window / cooldown | `5` failures / `60s` window / `30s` cooldown | `ProviderCircuitBreaker` |
| Minimum human calibration labels & weekly cap | `[30]` labels (testable lower override in fixtures), `weekly_cap` | `CalibrationSamplerConfig` / `GatePolicyConfig` |
| Outbox spool capacity & drop policy | `max_items=5000`, `drop_old`/`drop_new` | `OutboxTraceStore` |
| Retention periods | `30` days offline, `90` days prod | `RetentionPolicy` |

---

## Appendix C: Infrastructure Build Order

1. `FakeIdP`, `ScriptedGateway`, `FaultInjectingGateway`
2. `StatefulMockCRM` (with idempotency key enforcement)
3. `FakeClock`, `SeededRng`
4. `AuditChainVerifier`, `SanitizedStoreFixture`
5. `CassetteGateway`
