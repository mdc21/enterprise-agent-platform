# Phase 5 Acceptance Test Plan (231 Tests)

> **Enterprise Agent Platform · Companion to Phase 5 Specification (`WS1–WS7`, Cross-Cutting, Exit Criteria) · Settled Parameters Derived from `LOAD_BASELINE_PHASE4.md`**
>
> Every requirement (`R1.1`–`R7.8`), cross-cutting control (`T5-C-1`..`T5-C-8`), and exit criterion (`T5-X-1`..`T5-X-7`) has a 1-to-1 automated acceptance test decorated with `@pytest.mark.acceptance("T5-...")` and zero `@pytest.mark.skip` markers.


## 1. How to use this plan

Every requirement in the Phase 5 specification (R1.1 to R7.8), the cross-cutting rules and the exit criteria has acceptance tests here. A requirement is done only when all of its tests are automated, green in CI, and referenced by ID in the test code. Tests tagged [M] are manual reviews that need a recorded sign-off in the pull request.
Numbers in brackets are defaults from the specification, such as the 95% fidelity target or the 60-second rollback time. Keep them in configuration rather than in test code, and set them from the first baseline measurements.
The plan follows the same format and rules as the Phase 3.5 and Phase 4 acceptance plan, and the Phase 3.5 and Phase 4 suites must stay green throughout.

## 2. Conventions and shared test infrastructure

ID scheme. T5-<requirement>-<n>, for example T5-1.4-2. Cross-cutting tests use T5-C-<n> and exit tests use T5-X-<n>.
Type tags. [U] unit, [I] integration, [E] end to end, [S] security, [C] CI or workflow, [P] performance or load, [M] manual review.
Rules.
Mark each test with @pytest.mark.acceptance('T5-1.4-2'). A meta-test fails if an ID in this plan has no test, has two tests, or carries a skip marker.
A defect found in review first becomes a failing test committed as xfail(strict=True), and the fix removes the marker.
No acceptance test may call a live LLM provider or a live third-party service. Live runs belong to the nightly tier only.
Every test that touches time, sampling, clustering or ordering uses a fake clock or a fixed seed.
Partner data never enters the repository. Tests use sanitized synthetic derivatives, and any test that needs real partner data is an [M] test run in the partner’s environment.
New shared fixtures (in addition to those in the Phase 3.5 and Phase 4 plan)
Fixture
Purpose
GoldenTraceCorpus
Sanitized traces per mapping profile (LangGraph, PydanticAI, CrewAI, Google ADK, provider SDK), as live OTLP, OTLP JSON and protobuf files, and tool JSONL exports
FakeCollector
Sends OTLP to the receiver at controlled rates, with malformed and oversized variants
FakeTracingBackend
Pull API with cursors, used only if a connector is built
LabelledFailureSet
At least [200] failures with human cause labels, as sanitized derivatives
FakeEmbedder
Deterministic embeddings, with hosted and self-hosted doubles that record what text they receive
GitHubFake and FakeCodeHost
Doubles for the pull request provider interface
FakeKMS
Customer-managed key service double with sign, verify, rotation and revocation
RoutingPolicyConformanceKit
One suite run against the library, sidecar and gateway adapters
SequentialMonitorSim
Simulates A/A and regressed canaries with repeated looks
PlanOnlyAdapter
Dry-run environment adapter that counts attempted side effects
ScriptedUserSimulator and RecordedTranscripts
Seeded simulators and replayable sessions
TwoTenantHarness
Two tenants with separate keys, quotas and data for isolation tests

## 3. Decisions that shape the tests

Both hosting models. Tests for ingestion (WS1), routing (WS4) and operations (WS7) run in a self-hosted profile and a vendor-hosted profile. The vendor-hosted profile additionally asserts that no customer request traffic reaches vendor infrastructure.
OTLP by default. The OTLP receiver and file import are always tested. Connector tests (R1.4) apply only if a connector is built after the revisit trigger fires.
Three routing adapters. The routing library, sidecar and gateway plugin share one conformance suite. The library is delivered first, so its tests gate sub-phase 5c, and the other two adapters join the same suite when delivered.
At least three model families. Attribution and simulation tests assert the isolation rules against generator and judge, and that a tenant with fewer than three families gets a clear configuration error.
Customer-managed signing. Evidence tests run against FakeKMS, with a KMS-backed key as the default.
GitHub first. Pull request tests run against GitHubFake and also against a second fake host, to prove the provider interface.
Hosted embeddings by default. Clustering tests assert that only redacted text leaves, and that the per-tenant self-hosted switch sends nothing to the hosted provider.
NIST AI RMF template plus customer templates. Both use one schema and one test path.

## WS1: Trace ingestion and interoperability


### R1.1 OTLP receiver

- **T5-1.1-1 [S]** Given a request without a valid tenant API key, then the receiver returns 401 and stores nothing, and a key for tenant A cannot write into tenant B.
- **T5-1.1-2 [I]** Given spans that follow the pinned GenAI semantic-convention version and spans that use OpenInference-style attributes, then both are accepted and equivalent content produces the same ExecutionBundle.
- **T5-1.1-3 [C]** Given the pinned convention versions, then a build-time test compares the mapped attribute keys against the pinned lists, and an upgrade requires a deliberate test change.
- **T5-1.1-4 [I]** Given malformed, oversized or unsupported-version payloads, then the receiver rejects them with a clear error code, does not crash and increments a rejection counter.
- **T5-1.1-5 [P]** Given [N] spans per second from FakeCollector, then ingest sustains the rate with p95 acknowledgement under [X ms], recorded as the baseline.

### R1.2 Span-to-bundle mapping

- **T5-1.2-1 [U]** Given a golden trace with several LLM and tool spans in one turn, then one bundle results with ordered trajectory steps, tool-call records, input, output, token counts, cost and latency.
- **T5-1.2-2 [U]** Given a trace with two user turns in one session, then two bundles result, linked by the session ID.
- **T5-1.2-3 [U]** Given attributes the mapping does not understand, then they are stored in redacted form and counted in the per-source fidelity report, never dropped silently.
- **T5-1.2-4 [U]** Given spans that arrive out of order or late, then the final bundle equals the in-order result, and a trace missing its root span is flagged incomplete rather than guessed.

### R1.3 Declarative mapping profiles

- **T5-1.3-1 [C]** Given each shipped profile and its golden traces, then required-field fidelity is at least [95%].
- **T5-1.3-2 [U]** Given a new profile written only as YAML with no code, then it maps its golden traces and passes the same checks.
- **T5-1.3-3 [U]** Given an invalid profile (unknown field or bad path), then it fails validation at load time with the offending key named.
- **T5-1.3-4 [I]** Given a trace that matches no profile, then it is stored with the generic fallback mapping and flagged unprofiled.

### R1.4 Pull connectors (conditional)

- **T5-1.4-1 [C]** Given the default configuration, then no pull connector is enabled and OTLP is the only active ingest path.
- **T5-1.4-2 [I]** Given a connector built after the revisit trigger, then it passes the connector contract suite against FakeTracingBackend: read-only access, cursor-based incremental sync, resume after interruption, and idempotent upsert keyed by the source trace ID with no duplicates on re-sync.
- **T5-1.4-3 [S]** Given a connector credential with write scope, then the connector refuses to start.
- **T5-1.4-4 [M]** Given a partner names a tool that can neither forward OTLP nor provide trace files, then a decision record scoping the connector is approved before work begins.

### R1.5 Redaction at ingress

- **T5-1.5-1 [S]** Given seeded PII in inputs, outputs, tool arguments and span attributes, then a full scan of the database, queue, logs and exports finds no raw PII, because redaction runs before any write.
- **T5-1.5-2 [I]** Given the process is killed between receipt and redaction, then nothing unredacted is on disk after restart.
- **T5-1.5-3 [U]** Given a per-tenant attribute allow-list, then only allowed attributes survive and the others are dropped with a count.
- **T5-1.5-4 [U]** Given a stored trace, then it records the version of the redaction rules that produced it.

### R1.6 Sampling

- **T5-1.6-1 [I]** Given a configured budget and a mixed stream, then metadata is kept for every trace and full payloads only for failing and sampled traces.
- **T5-1.6-2 [I]** Given the payload budget is exhausted, then failing traces still take priority over sampled ones and the drop count is reported.
- **T5-1.6-3 [U]** Given a fixed seed, then the sampled set is reproducible.

### R1.7 Domain artifacts

- **T5-1.7-1 [U]** Given declarative extraction rules and a golden trace with retrieval spans, then domain_artifacts contains the retrieved documents with their IDs.
- **T5-1.7-2 [I]** Given a verifier that declares requires_artifacts and a trace that lacks them, then the result is not_evaluable with a reason, never silently skipped and never counted as passed.
- **T5-1.7-3 [I]** Given not_evaluable results, then they are excluded from reward statistics and reported separately in the gate report.
- **T5-1.7-4 [U]** Given an extraction rule that matches nothing, then the profile fidelity report shows it.

### R1.8 Task derivation

- **T5-1.8-1 [I]** Given real traces, then benchmark task candidates with input, derivable expected values and environment hints are created with status proposed.
- **T5-1.8-2 [S]** Given a proposed task, then it enters no dataset until the Phase 3.5 reviewed-promotion step records an approval.
- **T5-1.8-3 [I]** Given a proposed task that duplicates an existing normalized query, then it is merged or rejected as a duplicate.
- **T5-1.8-4 [I]** Given an approved task, then its split follows the stable hash, and a task assigned to test never appears in Fixer-visible data (leak scan).

### R1.9 Capability levels

- **T5-1.9-1 [I]** Given an agent with only traces, with verifier specs, with bundle files in a repository, with an adapter and datasets, and with a routing integration, then it is reported at L0, L1, L2, L3 and L4 respectively.
- **T5-1.9-2 [S]** Given an agent below L3, when promotion is attempted, then it is refused with the missing capability named, and L2 pull requests are labelled unverified and cannot be merged automatically.
- **T5-1.9-3 [E]** Given an agent at L1 reached with only OTLP and a verifier spec and no code change, then grading and calibration work end to end.

### R1.10 Trace file import

- **T5-1.10-1 [I]** Given the same trace as a live OTLP stream, as an OTLP JSON file and as a protobuf file, then the three imports yield equivalent bundles.
- **T5-1.10-2 [I]** Given a JSONL export from a tracing tool and its profile, then it imports with fidelity at or above target.
- **T5-1.10-3 [I]** Given the same file imported twice, then no duplicates are created, and each trace records the digest of its source file.
- **T5-1.10-4 [S]** Given a partner file, then it is stored only in that partner’s tenant and redacted at import, a scan finds no raw PII, and the original file is not retained beyond import unless configured.
- **T5-1.10-5 [I]** Given a retention period (fake clock), then imported data and file records are deleted at expiry and an audit event is written.
- **T5-1.10-6 [U]** Given a corrupt or truncated file, then valid records import, invalid records appear in an error report, and the import can resume.

## WS2: Fault attribution


### R2.1 Attribution record

- **T5-2.1-1 [I]** Given a failing trace, then an attribution record is stored with ranked causes, confidences, evidence pointers (span IDs, verifier explanations, artifact IDs) and the method used.
- **T5-2.1-2 [U]** Given every evidence pointer, then it resolves to an existing object in the same tenant, and a dangling pointer fails validation.
- **T5-2.1-3 [U]** Given tied confidences, then the ranking is deterministic through a fixed tie-break.

### R2.2 Layered methods

- **T5-2.2-1 [U]** Given the deterministic rules and golden failures, then tool error codes map to TOOL or ENVIRONMENT, empty retrieval to RETRIEVAL, and a cited deprecated document to RETRIEVAL.
- **T5-2.2-2 [I]** Given an offline adapter and a failure, when replaying with gold context, then a passing replay moves the cause to RETRIEVAL, and replays stop with budget_exceeded at the cost limit.
- **T5-2.2-3 [I]** Given a replay with a stubbed successful tool that passes, then the cause is TOOL.
- **T5-2.2-4 [S]** Given the LLM-assisted classifier, then its model family differs from both generator and judge (the isolation check rejects it otherwise), and out-of-taxonomy labels or evidence pointers not present in the input are rejected.
- **T5-2.2-5 [I]** Given a human override, then it is stored with actor and reason, supersedes the automatic result and is audited.
- **T5-2.2-6 [U]** Given the method order, then deterministic rules run first, and a decisive rule skips the costlier methods (a spy shows no LLM call).

### R2.3 Judge-error check

- **T5-2.3-1 [I]** Given a failure whose verifier is flagged judge_unverified, then agent-side cause confidences are lower and JUDGE ranks higher than for the same failure with a verified judge.
- **T5-2.3-2 [I]** Given a verifier with a history of judge-human disagreement on similar items, then the attribution cites that history as evidence.

### R2.4 Routing by cause

- **T5-2.4-1 [U]** Given each cause class, then routing is INSTRUCTION to prompt patches, RETRIEVAL to retrieval configuration, TOOL to tool descriptions or retry policy, ENVIRONMENT to an incident record, MODEL to a model recommendation, JUDGE to the calibration queue and SPEC to dataset review (parametrized).
- **T5-2.4-2 [U]** Given UNKNOWN, then the failure goes to human triage and no automatic action is taken.
- **T5-2.4-3 [I]** Given a mixed cluster, then each failure is routed independently and the cluster summary shows the split.

### R2.5 Exclusion of non-agent faults

- **T5-2.5-1 [I]** Given injected 429, 404 and timeout faults, then the affected failures are attributed to ENVIRONMENT and never reach Fixer input (payload scan).
- **T5-2.5-2 [I]** Given failures attributed to ENVIRONMENT, JUDGE or SPEC, then they are excluded from agent-penalizing reward statistics and counted separately in the report.
- **T5-2.5-3 [I]** Regression replay: given the sanitized stored evaluations that carried verifier errors, then none contributes to Fixer input.

### R2.6 Attribution quality

- **T5-2.6-1 [I]** Given LabelledFailureSet, then precision and recall are computed per class and written to a report artifact.
- **T5-2.6-2 [I]** Given a class with precision below [0.8], then automatic routing is disabled for it and its failures go to human triage.
- **T5-2.6-3 [M]** Given the labelled set, then at least two reviewers labelled it with agreement recorded, it contains no partner data, and sign-off is recorded in the PR.

### R2.7 Reporting

- **T5-2.7-1 [I]** Given a fixer run, then the audit report contains an attribution summary with counts per class, excluded failures and the confidence distribution.
- **T5-2.7-2 [E]** Given the trace viewer, then each failing trace shows its attribution with evidence links that resolve.

## WS3: Fixer v2


### R3.1 Three-way split

- **T5-3.1-1 [U]** Given task IDs, then assignment to train, dev and test follows the stable hash, matches golden vectors and keeps ratios within [60/20/20 ± 3 points] over 1,000 IDs.
- **T5-3.1-2 [I]** Given an existing 70/30 dataset, then migration maps validation tasks to test and splits train tasks between train and dev, loses nothing and records the dataset digest.
- **T5-3.1-3 [I]** Given a Fixer run, then the test split is not read before candidate selection: a spy on dataset access fails the run if a test file is opened early.
- **T5-3.1-4 [I]** Given a test-set version with an attempt budget of [5], then the sixth attempt is refused with test_budget_exhausted until the set is rotated or extended.
- **T5-3.1-5 [I]** Given a dataset below the minimum size, then the platform runs in propose-only mode and refuses promotion with an explanation.

### R3.2 Clustering

- **T5-3.2-1 [U]** Given a fixed seed and the same failures, then clusters and cluster IDs are identical across runs and machines.
- **T5-3.2-2 [U]** Given failures added later, then existing cluster IDs stay stable and only new or merged clusters change (stability test with a stated tolerance).
- **T5-3.2-3 [I]** Given a cluster, then the Fixer receives a cluster summary and representative traces within the token budget, and prompt files appear whole or by whole sections, never cut mid-text (section-boundary check, no truncation marker).
- **T5-3.2-4 [S]** Given the embedding step, then it runs only on redacted text (spy), and with the per-tenant self-hosted setting no text is sent to the hosted provider (network double).
- **T5-3.2-5 [U]** Given a labelled toy set with known groups, then clustering purity is at least [X].

### R3.3 Proposal strategies

- **T5-3.3-1 [U]** Given the ProposalStrategy interface, then the LLM Fixer, a template strategy and a wrapped third-party optimizer stub all return typed patch sets and pass one strategy contract suite.
- **T5-3.3-2 [S]** Given a strategy that returns an untyped or out-of-bounds patch, then validation rejects it and the gate is never reached.
- **T5-3.3-3 [S]** Given a strategy that targets a protected path, then it is rejected (reuses the Phase 3.5 protected-path suite).
- **T5-3.3-4 [U]** Given [k] candidate patch sets requested per cluster, then exactly [k] are produced, each with a unique content hash.

### R3.4 Inner loop

- **T5-3.4-1 [I]** Given candidates and the dev set with [N] trials, then evaluation uses paired statistics and ranks candidates deterministically for a fixed seed.
- **T5-3.4-2 [U]** Given two patches that edit different sections, then they combine into one candidate. Given two that edit the same section, then they are flagged as conflicting and not combined.
- **T5-3.4-3 [I]** Given a budget in tokens, cost or wall-clock time, then the loop stops at the first limit reached and reports which one.
- **T5-3.4-4 [I]** Given no improvement over [3] rounds, then the loop stops early as a plateau.
- **T5-3.4-5 [I]** Given an interrupted run, then resuming produces the same candidate set with no duplicate evaluations.

### R3.5 Guard set

- **T5-3.5-1 [I]** Given a candidate that regresses any guard case, then it is rejected with the case IDs listed.
- **T5-3.5-2 [I]** Given a promoted fix, then its originating failures are added to the guard set after review and evaluated on later runs.
- **T5-3.5-3 [U]** Given critical safety cases, then they are always in the guard set regardless of size caps.

### R3.6 Approval tiers

- **T5-3.6-1 [U]** Given each patch action type and target path, then the tier matches the policy table (parametrized across all types).
- **T5-3.6-2 [S]** Given a tier 3 target (code, topology or a protected file), then no patch is applied and the platform only drafts an issue with the evidence attached.
- **T5-3.6-3 [I]** Given tier 0 with a policy that makes approval optional, then the candidate may proceed without approval. Given tier 1, then reviewer approval is required. Given tier 2, then two distinct approvers are required and the output is a recommendation.
- **T5-3.6-4 [S]** Given the tier policy file, then it lives in protected policy, and a candidate that edits it is rejected as tampering.
- **T5-3.6-5 [U]** Given a patch set that mixes tiers, then the highest tier applies to the whole candidate.

### R3.7 Pull request delivery

- **T5-3.7-1 [I]** Given a promotable candidate and GitHubFake, then branch fixer/<run_id> is created with the bundle diff, and the body is generated from the audit report with tier labels.
- **T5-3.7-2 [S]** Given the app credential, then it has only the permissions needed for contents and pull requests on the target repository, and a broader scope fails startup validation.
- **T5-3.7-3 [C]** Given the opened pull request, then the Phase 4 CI gate runs on it and its verdict appears as a check.
- **T5-3.7-4 [I]** Given FakeCodeHost behind the provider interface, then it passes the same contract suite as GitHubFake without changes to the pull request generation code.
- **T5-3.7-5 [S]** Given an unverified (L2) pull request, then it carries the unverified label and auto-merge is disabled.

### R3.8 Rejection memory

- **T5-3.8-1 [I]** Given a rejected patch, then its hash and reason are stored and the same hash is not proposed again.
- **T5-3.8-2 [I]** Given a patch whose embedding similarity to a rejected patch exceeds [0.95], then it is suppressed with a reference to the earlier rejection.
- **T5-3.8-3 [I]** Given a strategy run, then the rejection history is part of its input.

### R3.9 Safety scanning

- **T5-3.9-1 [S]** Given a failing trace whose input contains an injected instruction, then the Fixer prompt keeps it inside a delimited untrusted block (snapshot), and a patch that repeats it is flagged.
- **T5-3.9-2 [S]** Given patches containing a secret pattern, a policy-violating phrase or an injection marker, then the scan blocks them before evaluation.
- **T5-3.9-3 [S]** Given a protected prompt clause, then edits to it are rejected (reuses the Phase 3.5 suite).

### R3.10 Cost reporting and multi-objective mode

- **T5-3.10-1 [I]** Given a run, then the report states the cost per stage and in total, within the configured budget.
- **T5-3.10-2 [I]** Given multi-objective mode with latency and cost as constraints, then candidates outside the bounds are excluded and the report shows the Pareto set of the rest.
- **T5-3.10-3 [U]** Given a fixture with a known answer, then the Pareto computation returns exactly that set.

### R3.11 Reproducibility

- **T5-3.11-1 [I]** Given a run manifest, then a replay with recorded responses reproduces the same candidates and verdict.
- **T5-3.11-2 [C]** Given the Fixer code, then a scan for unseeded random calls fails CI if it finds any.

## WS4: Progressive delivery


### R4.1 Weighted routing and the routing-policy contract

- **T5-4.1-1 [U]** Given the active alias extended to weights, then weights must sum to 100, reference existing immutable versions, and invalid policies are rejected.
- **T5-4.1-2 [U]** Given a sticky key (user or session), then the same key always resolves to the same version for the life of the policy, and over [10,000] keys the observed split is within [± 2 points] of the weights.
- **T5-4.1-3 [S]** Given a routing-policy document, then it is signed, and every adapter rejects an unsigned or tampered policy.
- **T5-4.1-4 [I]** Given RoutingPolicyConformanceKit, then the in-process library passes the suite (weights, stickiness, kill switch, last-known-good and fail-safe to baseline), and the sidecar and gateway plugin join the same suite when they are delivered.
- **T5-4.1-5 [I]** Given the policy source is unreachable, then adapters use the last-known-good policy until its TTL expires and then fall back to the baseline version, never to a canary (fake clock).
- **T5-4.1-6 [S]** Given the vendor-hosted profile, then a network capture shows no customer request traffic reaching vendor infrastructure, only redacted traces going out and signed policy coming in.
- **T5-4.1-7 [I]** Given a deployment record, then it stores agent, from, to, strategy, state and actor, and every state change is an audit event.
- **T5-4.1-8 [P]** Given the library adapter, then resolution overhead is under [1 ms] at p95, and the sidecar and gateway overhead is recorded as a baseline when delivered.

### R4.2 Strategies

- **T5-4.2-1 [I]** Given canary stages [1%, 5%, 25%, 100%], then weights step through them in order and no stage is skipped.
- **T5-4.2-2 [S]** Given the immediate strategy, then it is refused for tier 1 and above and allowed only for tier 0 where policy permits.
- **T5-4.2-3 [I]** Given shadow, canary and immediate, then each is selectable by policy and recorded in the deployment record.

### R4.3 Shadow runs without side effects

- **T5-4.3-1 [E]** Given the IT/CRM agent in shadow mode on [100] live-like requests, then CRM state is identical before and after, shown by a state diff with zero mutations.
- **T5-4.3-2 [I]** Given mutating tools in shadow mode with PlanOnlyAdapter, then they return stubbed results, the adapter counts no attempted real side effects, and Hook 1 is still evaluated and logged.
- **T5-4.3-3 [I]** Given shadow outputs, then they are flagged and never delivered to users (assertion on the response path).
- **T5-4.3-4 [S]** Given an adapter with mutating tools that does not declare supports_dry_run, then shadow is refused and canary with tier-based approval is offered instead.

### R4.4 Guardrails and sequential monitoring

- **T5-4.4-1 [I]** Given the guardrail metrics (verifier reward, blocking-failure rate, HITL rate, fallback rate, degraded-assurance rate, latency, cost and available feedback), then all are computed for canary and control over the same time window.
- **T5-4.4-2 [U]** Given thresholds fixed at deployment creation, then they cannot be edited after the first stage starts, and a change requires a new deployment.
- **T5-4.4-3 [U]** Given [1,000] simulated A/A canaries with repeated looks (SequentialMonitorSim), then the false-alarm rate stays within [5%].
- **T5-4.4-4 [U]** Given a simulated true regression of [size], then detection occurs within [N] requests with power of at least [80%].
- **T5-4.4-5 [I]** Given too little traffic for a stage, then the stage holds with insufficient_data and neither advances nor rolls back on noise.

### R4.5 Automatic rollback

- **T5-4.5-1 [E]** Given an injected regression that breaches a guardrail, then weights are restored within [60 s] of detection, the deployment is rolled_back, and an audit event and a notification are emitted.
- **T5-4.5-2 [I]** Given a rollback, then only the policy changes (no code deployment or customer action) and every adapter picks it up within the propagation target.
- **T5-4.5-3 [I]** Given the policy push channel is down, then adapters poll within the refresh interval, and the worst-case propagation time is measured and reported.
- **T5-4.5-4 [I]** Given a rollback that races a stage change, then the final state is rolled back (concurrency test).

### R4.6 Stage advancement

- **T5-4.6-1 [I]** Given a tier 0 change within policy, then stages advance automatically when their checks pass.
- **T5-4.6-2 [S]** Given tier 1 or above, then advancing past [25%] requires a recorded human approval, and tier 2 requires four-eyes approval.
- **T5-4.6-3 [I]** Given any failed check, then the deployment holds at its current stage.

### R4.7 Holdback

- **T5-4.7-1 [I]** Given full rollout, then a [1 to 5%] holdback stays on the previous version for [14] days (fake clock) and is then retired with an audit event.
- **T5-4.7-2 [I]** Given slow drift simulated against the holdback, then a drift alert fires.

### R4.8 Controls

- **T5-4.8-1 [E]** Given the global kill switch, then automatic advancement stops for all deployments within [N s] and in-flight stages hold.
- **T5-4.8-2 [I]** Given a change-freeze window, then deployments cannot advance inside it and the refusal names the window.
- **T5-4.8-3 [I]** Given an agent with an active deployment, then a second concurrent deployment for the same agent is refused.

### R4.9 Evidence snapshots

- **T5-4.9-1 [I]** Given each stage transition, then an evidence snapshot with metrics, decision and actor is written to the audit trail, and the chain verifies.

## WS5: Multi-turn and simulation


### R5.1 Session schema

- **T5-5.1-1 [U]** Given a session record, then it holds ordered turns, a goal and an outcome, with one ExecutionBundle per turn linked by session ID, and it validates against the schema.
- **T5-5.1-2 [U]** Given single-turn bundles stored by Phase 4, then migration to the new schema version is lossless (golden fixtures), and an unknown future version fails with an explicit error.
- **T5-5.1-3 [I]** Given turns that arrive out of order, then the session is assembled in turn order.

### R5.2 Scenarios

- **T5-5.2-1 [U]** Given a scenario with persona, goal, constraints, hidden facts, termination conditions, maximum turns and environment seed, then it validates, and a missing required field is named in the error.
- **T5-5.2-2 [I]** Given hidden facts, then the agent cannot see them (leak test on the agent-visible context) while the simulator can.
- **T5-5.2-3 [I]** Given termination conditions and a turn limit, then a session ends at the first condition met, and reaching the limit is recorded as max_turns_reached.

### R5.3 User simulators

- **T5-5.3-1 [U]** Given scripted and rule-based simulators with the same seed, then their transcripts are identical across runs.
- **T5-5.3-2 [S]** Given an LLM simulator from the generator’s family or the judge’s family, then the isolation check rejects it. Under the stricter policy, a simulator from the same provider as either is also rejected.
- **T5-5.3-3 [S]** Given simulator prompts, then they are protected files, and a Fixer patch that targets them is rejected.
- **T5-5.3-4 [I]** Given recorded transcripts, then replay reproduces the session with no LLM call.
- **T5-5.3-5 [U]** Given a tenant configured with fewer than three model families, then the first attribution or simulation run fails with a clear configuration error.

### R5.4 Session-level verifiers

- **T5-5.4-1 [U]** Given scope: turn and scope: session, then turn verifiers run once per turn and session verifiers run once per session over the full transcript.
- **T5-5.4-2 [U]** Given a labelled fixture of sessions, then the goal-completion, policy-adherence, consistency, efficiency and escalation verifiers each return the expected score.
- **T5-5.4-3 [I]** Given a session verifier error, then the Phase 3.5 fail-closed rules apply, with no silent pass.

### R5.5 Aggregation and variance

- **T5-5.5-1 [U]** Given per-turn rewards and a session verdict, then aggregation follows the documented formula on a worked example.
- **T5-5.5-2 [U]** Given [N] trials per scenario, then variance is computed at session level and the gate’s paired unit is the scenario.
- **T5-5.5-3 [I]** Given the gate on scenarios, then the Phase 3.5 verdict table applies unchanged, and A/A false promotion stays at or below [5%].

### R5.6 Trajectory checks

- **T5-5.6-1 [U]** Given a trajectory with the same tool call repeated [3] times, then loop detection flags it.
- **T5-5.6-2 [U]** Given redundant calls with identical arguments and results, then they are counted and reported.
- **T5-5.6-3 [U]** Given a tool error followed by a successful alternative, then recovery scores positively, and without recovery it scores negatively.
- **T5-5.6-4 [I]** Given a step budget, then exceeding it ends the session with step_budget_exceeded and a failing verdict.

### R5.7 Session clustering and localization

- **T5-5.7-1 [I]** Given a labelled set of failing sessions with a known first bad turn, then localization accuracy is at least [80%].
- **T5-5.7-2 [U]** Given session failures, then clustering and attribution run at session level with the first-bad-turn evidence attached.

### R5.8 Simulator validity

- **T5-5.8-1 [I]** Given sampled sanitized real sessions and simulated sessions, then a validity report compares length, tool-use patterns and goal-completion rates, and is stored with the run.
- **T5-5.8-2 [S]** Given a Fixer patch that targets simulator configuration, then it is rejected.

### R5.9 Multi-turn reference agent

- **T5-5.9-1 [E]** Given the multi-turn, tool-iterating reference agent, then it runs through the benchmark and gate at scenario level with N=3.
- **T5-5.9-2 [I]** Given its tools and environment adapter, then it passes the Phase 4 async adapter contract and the contract kit.
- **T5-5.9-3 [E]** Given a seeded bug in which the agent loops on a tool error, then loop detection and the session verifier catch it, and Fixer v2 produces a tier 0 or tier 1 candidate that the gate promotes.

## WS6: Audit evidence packs


### R6.1 Pack contents

- **T5-6.1-1 [I]** Given a promotion, then a pack is generated with the manifest of artifact digests (bundle, evaluator, datasets, judge models and prompt hashes), the gate report, calibration status, approvals and actors, attribution summary, deployment timeline, incident and rollback records, redaction counts with the rules version, and the audit chain verification result.
- **T5-6.1-2 [I]** Given a deployment and a monthly period, then a pack is generated for each trigger with the correct scope.
- **T5-6.1-3 [U]** Given a missing required section, then generation fails with the section named and produces no partial pack.
- **T5-6.1-4 [P]** Given a promotion with [N] evaluations, then pack generation completes within [2 min], and the measured time is recorded.

### R6.2 Integrity and signing

- **T5-6.2-1 [U]** Given a pack, then it is content-addressed, and changing any byte changes its digest and makes verify-pack fail offline.
- **T5-6.2-2 [S]** Given FakeKMS with a customer-managed key, then the platform stores only a key reference and requests signatures through the service, and a scan of storage and logs finds no key material.
- **T5-6.2-3 [I]** Given the default configuration, then a KMS-backed key is used. After a key rotation, packs signed with the old key version still verify.
- **T5-6.2-4 [S]** Given a revoked or unavailable key, then pack generation fails closed with a clear error and no unsigned pack is issued.
- **T5-6.2-5 [E]** Given a pack copied to a machine with no network and no platform, then verify-pack verifies it using only the public key.

### R6.3 Formats

- **T5-6.3-1 [U]** Given the JSON pack, then it validates against its versioned schema.
- **T5-6.3-2 [I]** Given the HTML or PDF rendering, then it shows the same values as the JSON (consistency test on a fixture).
- **T5-6.3-3 [C]** Given a schema change, then the version is bumped and a migration note is required.

### R6.4 Mapping templates

- **T5-6.4-1 [U]** Given the default NIST AI RMF template, then every pack section maps to at least one control, and every mapped control exists in the template.
- **T5-6.4-2 [I]** Given a customer-defined template that uses the same schema, then it renders into a pack and does not alter the underlying evidence.
- **T5-6.4-3 [U]** Given an invalid customer template, then it fails validation with the offending entries named.
- **T5-6.4-4 [M]** Given a rendered mapping, then it carries the statement that the platform makes no compliance claims, and the customer’s compliance function reviews it with sign-off recorded.

### R6.5 Payload exclusion

- **T5-6.5-1 [S]** Given a default pack, then a scan finds no raw payloads (inputs, outputs or tool arguments).
- **T5-6.5-2 [S]** Given a payload export request, then it requires approval from an authorized role, and the approval and the exported item list are audited.

### R6.6 Replay kit

- **T5-6.6-1 [E]** Given a replay kit, then re-running the gate offline reproduces the original verdict and statistics.
- **T5-6.6-2 [S]** Given a replay kit, then it contains configurations and recorded responses only, with no secrets and no raw payloads (scan).

### R6.7 Retention and legal hold

- **T5-6.7-1 [I]** Given the Phase 4 retention policy (fake clock), then packs expire accordingly and an audit event records each deletion.
- **T5-6.7-2 [I]** Given a legal-hold flag, then held packs and their source evidence are not purged, and releasing the hold resumes the schedule.

## WS7: Enterprise operations and scale


### R7.1 Helm chart and hosting profiles

- **T5-7.1-1 [E]** Given a clean test cluster, then helm install brings the API, workers, outbox shipper and OTLP receiver to ready, and the smoke test passes.
- **T5-7.1-2 [S]** Given the rendered manifests, then pods run as non-root under restricted pod security, network policies allow only the declared flows, and no secret values appear in the manifests.
- **T5-7.1-3 [I]** Given worker load, then autoscaling adds and removes workers within the configured bounds.
- **T5-7.1-4 [E]** Given the vendor-hosted profile, then only control-plane components run on the vendor side, and the customer-side components (routing library or sidecar, OTLP exporter) are packaged separately and run in the customer’s environment.
- **T5-7.1-5 [I]** Given external and in-cluster Postgres, then both configurations pass the same smoke test.

### R7.2 Multi-tenancy

- **T5-7.2-1 [S]** Given TwoTenantHarness, then through every API route (generated route matrix) tenant A cannot read, list, count, modify or delete tenant B’s data.
- **T5-7.2-2 [S]** Given the application database role, then row-level security is enforced: a query without a tenant context returns no rows, and direct SQL under the wrong tenant context returns none of tenant B’s rows.
- **T5-7.2-3 [I]** Given per-tenant quotas and rate limits, then a tenant that exceeds them is throttled without affecting other tenants (noisy-neighbour test).
- **T5-7.2-4 [S]** Given per-tenant provider credentials, then tenant A’s requests never use tenant B’s keys (spy), and keys are not logged.
- **T5-7.2-5 [I]** Given the data-residency flag, then a tenant pinned to a region cannot have data written to another region’s store.
- **T5-7.2-6 [S]** Given queue jobs, caches and the outbox, then each carries the tenant ID, and a worker cannot process a job outside its tenant context.

### R7.3 Single sign-on

- **T5-7.3-1 [S]** Given an OIDC login, then group claims map to platform roles as configured, and a user in no mapped group has no access.
- **T5-7.3-2 [S]** Given a removed group membership, then access is revoked at the next token refresh and within [N min].
- **T5-7.3-3 [I]** Given SCIM provisioning where enabled, then user create, update and deactivate are reflected in the platform and audited.

### R7.4 Backup and restore

- **T5-7.4-1 [E]** Given a backup and a restore drill into a clean environment, then data is intact, the audit chain verifies, and the measured RPO and RTO are recorded against the targets.
- **T5-7.4-2 [I]** Given a restore, then sequence numbers and the hash chain continue without gaps, and new events chain from the last restored event.
- **T5-7.4-3 [M]** Given the runbook, then someone who did not write it follows it in a drill, and the result is signed off.

### R7.5 Supply chain

- **T5-7.5-1 [C]** Given a release build, then an SBOM is produced and attached to the release.
- **T5-7.5-2 [C]** Given container images, then they are signed, and deployment verifies the signatures at admission.
- **T5-7.5-3 [C]** Given dependencies, then they are pinned, and a vulnerability scan fails the build on findings above the agreed severity.

### R7.6 Upgrades and compatibility

- **T5-7.6-1 [E]** Given a deployment at release n-1 with data, then upgrading to release n succeeds, migrations apply, and a request load during the upgrade produces no failed requests.
- **T5-7.6-2 [C]** Given plugin interfaces, then a compatibility suite runs the previous release’s reference plugins against the new core and fails on any breakage not announced within the deprecation window.
- **T5-7.6-3 [I]** Given a rollback of the upgrade, then data written during the upgrade window remains readable.

### R7.7 Self-observability

- **T5-7.7-1 [I]** Given injected ingest lag, queue depth, judge error rate and a rollout state change, then each metric appears in the dashboard definition and triggers its alert rule (rule tests).
- **T5-7.7-2 [C]** Given the dashboard and alert files, then they validate against their schemas and reference only metrics that exist.

### R7.8 Capacity

- **T5-7.8-1 [P]** Given the Phase 4 load baseline, then capacity targets for traces per day and concurrent gate checks are set from it and recorded.
- **T5-7.8-2 [P]** Given a load test at the target rates for [1 hour], then the error rate stays below [0.1%], no queue grows without bound, and latency stays within the recorded budget.

## Cross-cutting requirements: tests

- **T5-C-1 [S]** Given the logs from a full run from ingest to deployment with seeded customer content, then the logs contain none of it.
- **T5-C-2 [S]** Given any third-party credential, then it lives only in the secret manager, and rotation takes effect without a restart.
- **T5-C-3 [C]** Given a schema change, then a migration from the previous release exists and passes on golden fixtures.
- **T5-C-4 [C]** Given plugin interfaces, then semantic versioning is enforced and removal requires the deprecation window of [2] releases.
- **T5-C-5 [C]** Given an upgrade of an OpenTelemetry convention version, then the upgrade test runs on the golden traces before the pin changes.
- **T5-C-6 [I]** Given per-tenant budgets for judging, attribution, search and simulation, then exceeding one produces an explicit budget_exceeded state and no further spend in that category.
- **T5-C-7 [I]** Given a worker killed during ingest, attribution, a Fixer run and a simulation, then each resumes idempotently with no duplicates.
- **T5-C-8 [C]** Given the testing rules, then the meta-test confirms that every Phase 5 ID has exactly one test, that no live LLM or third-party call occurs, that seeds are fixed, and that a repository scan finds no partner data.

## Phase 5 exit criteria: tests

- **T5-X-1 [M]** Given two design partners running on their own traces, then fidelity and attribution targets are measured and met, or waived with a named approver and a recorded reason, and the results appear in the evidence pack.
- **T5-X-2 [E]** Given a partner agent, then a tier 0 or tier 1 change goes from failure cluster through pull request, gate, canary and full rollout with a signed evidence pack that verifies offline, rehearsed first on the reference agent.
- **T5-X-3 [E]** Rehearsal: a deliberately bad candidate is rolled back automatically within the target time, and the kill-switch demonstration passes.
- **T5-X-4 [E]** The multi-turn reference agent passes the gate with session-level verifiers (T5-5.9-1).
- **T5-X-5 [E]** End-to-end A/A: [200] Fixer v2 searches on identical bundles, including repeated attempts against the same test set and across a budget rotation, show a false-promotion rate at or below [5%].
- **T5-X-6 [E]** The Helm install, the n-1 upgrade, the restore drill and the tenant isolation tests pass (T5-7.1-1, T5-7.6-1, T5-7.4-1 and T5-7.2-1).
- **T5-X-7 [C]** All Phase 5 acceptance tests are automated and green, and the Phase 3.5 and Phase 4 suites remain green.

## Appendix A: Test counts

Scope
Tests
WS1 Trace ingestion and interoperability
41
WS2 Fault attribution
22
WS3 Fixer v2
43
WS4 Progressive delivery
33
WS5 Multi-turn and simulation
28
WS6 Audit evidence packs
22
WS7 Enterprise operations and scale
27
Cross-cutting
8
Exit criteria
7
Total
231
Tests in R1.4 apply only if a connector is built after the revisit trigger fires, and the sidecar and gateway parts of R4.1 and R4.8 join the shared suite when those adapters are delivered.

## Appendix B: Sub-phase gates and the tests that close them

Sub-phase
Gate
Tests that must be green
5a Interop and attribution
DP1
T5-1.3-1, T5-1.9-3, T5-1.10-2, T5-2.6-1, T5-2.6-2, plus the partner run in T5-X-1
5b Fixer v2
DP2
T5-3.1-3, T5-3.5-1, T5-3.6-1, T5-3.7-3, T5-3.11-1
5c Delivery
DP3
T5-4.1-4, T5-4.3-1, T5-4.5-1, T5-4.8-1
5d Simulation, evidence, operations
DP4
T5-5.9-1, T5-6.2-5, T5-7.1-1, T5-7.4-1

## Appendix C: Parameters to settle before writing the tests

Parameter
Default in this plan
Decide by
Required-field fidelity target
95%
Start of 5a
Attribution precision per class, and labelled set size
0.8 and 200 failures
Start of 5a
Ingest throughput and p95 acknowledgement time
Set from the Phase 4 baseline
Start of 5a
Payload sampling budget
Set per tenant tier
Start of 5a
Split ratios and test attempt budget
60/20/20 and 5
Start of 5b
Candidates per cluster, trials per candidate, plateau rounds
To be set, plateau of 3 rounds
Start of 5b
Rejection similarity threshold
0.95
Start of 5b
Canary stages and minimum traffic per stage
1%, 5%, 25%, 100%; minimum to be set
Start of 5c
Rollback time and policy propagation target
60 s; propagation to be set
Start of 5c
Sequential monitor false-alarm rate and power
5% and 80%
Start of 5c
Holdback size and duration
1 to 5% for 14 days
Start of 5c
Last-known-good policy TTL
To be set
Start of 5c
First-bad-turn localization accuracy
80%
Start of 5d
Evidence pack generation time
2 minutes
Start of 5d
RPO and RTO
To be set
Start of 5d
Capacity targets and error-rate budget
From the Phase 4 baseline; 0.1%
Start of 5d

## Appendix D: Suggested build order for the test infrastructure

TwoTenantHarness, GoldenTraceCorpus and FakeCollector, because tenant isolation and ingestion tests underpin every later workstream.
FakeEmbedder and LabelledFailureSet, needed by attribution and clustering.
GitHubFake, FakeCodeHost and FakeKMS, needed by Fixer v2 delivery and evidence signing.
PlanOnlyAdapter, RoutingPolicyConformanceKit and SequentialMonitorSim, needed for sub-phase 5c.
ScriptedUserSimulator and RecordedTranscripts, which can start earlier on the reference agents.

---

## Appendix C (Settled Parameters from `LOAD_BASELINE_PHASE4.md` & User Decisions)

| Parameter | Settled Value | Rationale / Reference |
|---|---|---|
| Required-field fidelity target (`T5-1.3-1`, `T5-1.10-2`) | `>= 95%` | Spec default |
| Attribution precision per class & labelled set size (`T5-2.6-1`, `T5-2.6-2`) | `>= 0.80`, `>= 200` failures | Spec default (`LabelledFailureSet`) |
| Ingest throughput & p95 ack latency (`T5-1.1-5`) | `200 spans/s`, `p95 <= 50 ms` | Derived from `LOAD_BASELINE_PHASE4.md` (`gated_outbox` `158.8 RPS` / `p95=7.14ms`; `gated_sqlite` `614.9 RPS` / `p95=22.90ms`) |
| Payload sampling budget (`T5-1.6-1`, `T5-1.6-2`) | Tenant-configurable (default `50%` pass sampling; `100%` fail priority) | Failure-first retention budget |
| Split ratios & test attempt budget (`T5-3.1-1`, `T5-3.1-4`) | `60% train / 20% dev / 20% test`, max `5` test evaluations per benchmark version | Stable SHA-256 hash + budget exhaustion |
| Clustering & Fixer v2 search defaults (`T5-3.2-5`, `T5-3.3-4`, `T5-3.4-4`) | Purity `>= 0.85`, `k = 3` candidates/cluster, `N = 3` trials/candidate, `3` plateau rounds | Deterministic clustering & plateau stop |
| Embeddings default (`R3.2`, `T5-3.2-4`) | `local-hash` / Ollama default (`allow_hosted_embeddings=False`), explicit opt-in tested for hosted redacted text | Privacy-first local default + explicit hosted flag |
| Rejection similarity threshold (`T5-3.8-2`) | `0.95` | Spec Appendix C default |
| Canary stages & min traffic/stage (`T5-4.2-1`, `T5-4.4-5`) | `[1%, 5%, 25%, 100%]`, min `30` requests/stage | Sequential guardrail statistical floor |
| Rollback time, LKG TTL, poll & kill-switch SLA (`T5-4.1-5`, `T5-4.5-1`, `T5-4.5-3`, `T5-4.8-1`) | Rollback `<= 60 s`, policy poll/propagation `<= 30 s` (`15 s` poll), LKG TTL `= 300 s`, kill-switch `<= 15 s` | Deterministic clock SLA validation |
| Sequential monitor FAR & power (`T5-4.4-3`, `T5-4.4-4`) | FAR `<= 5%`, regression size `-0.12` detected within `N = 60` requests at `>= 80%` power | `SequentialMonitorSim` OBF/alpha-spending boundary |
| Holdback size & duration (`T5-4.7-1`) | `2%` (within `1-5%` band) for `14` days | Continuous post-rollout drift detection |
| Multi-turn loop & localization accuracy (`T5-5.6-1`, `T5-5.7-1`) | Loop threshold `= 3` repeats; first-bad-turn localization accuracy `>= 80%` | Session verifier + trajectory tracker |
| Evidence pack generation SLA (`T5-6.1-4`) | `<= 120 s` (`2 min`) for `N = 500` evaluations (default `FakeKMS` signer) | Fast Ed25519 / KMS signing pipeline |
| RPO, RTO, OIDC revocation (`T5-7.3-2`, `T5-7.4-1`) | `RPO <= 15 min (900 s)`, `RTO <= 1 h (3600 s)`, OIDC revocation `<= 5 min` | Backup/restore drill & token TTL ceiling |
| Capacity targets & soak error budget (`T5-7.8-1`, `T5-7.8-2`) | Derived from `LOAD_BASELINE_PHASE4.md` (`>= 150` req/s sustained outbox, `<= 0.1%` error over simulated `1 hour`) | Accelerated simulated load soak |
| Design partner waiver (`T5-X-1`, `T5-2.6-3`) | Formal **Synthetic-Only Partner Waiver** recorded in `CLAIMS_REGISTER.md` + `.github/PULL_REQUEST_TEMPLATE.md` | Active until external partner onboarding |

