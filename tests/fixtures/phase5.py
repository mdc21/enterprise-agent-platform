"""Shared Phase 5 acceptance test fixtures (Appendix D of Phase 5 Acceptance Test Plan).

Fixtures implemented cleanly offline (zero live LLM/3rd-party calls):
1. TwoTenantHarness
2. GoldenTraceCorpus
3. FakeCollector
4. FakeTracingBackend
5. FakeEmbedder
6. LabelledFailureSet
7. GitHubFake & FakeCodeHost
8. FakeKMS
9. PlanOnlyAdapter
10. RoutingPolicyConformanceKit
11. SequentialMonitorSim
12. RecordedTranscripts
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from eval_framework.adapters.base import EnvironmentAdapter
from eval_framework.auth import TenantAPIKeyManager
from eval_framework.evidence_pack import KeySigner, SignatureEnvelope
from eval_framework.fixer_v2 import (
    ClusterEmbedder,
    GitProvider,
    LocalHashClusterEmbedder,
    PRCreateResult,
)
from eval_framework.ingest import (
    TraceIngestor,
    encode_otlp_protobuf_minimal,
)
from eval_framework.progressive_delivery import (
    LibraryRoutingAdapter,
    RoutingAdapter,
    RoutingPolicy,
    sequential_boundary_z,
    sign_routing_policy,
    verify_routing_policy,
)
from eval_framework.schemas import ExecutionBundle
from eval_framework.simulation import SessionRecord
from eval_framework.trace_store import SQLiteTraceStore
from tests.fixtures.fake_clock import FakeClock
from tests.fixtures.fake_idp import FakeIdP

# ---------------------------------------------------------------------------
# 1. TwoTenantHarness
# ---------------------------------------------------------------------------


class TwoTenantHarness:
    """Two isolated tenants with distinct API keys, JWT claims, quotas & storage."""

    def __init__(self, tmp_path: Path, *, hmac_secret: str = "phase5-test-secret") -> None:
        self.tmp_path = tmp_path
        self.idp = FakeIdP(secret=hmac_secret)
        self.key_manager = TenantAPIKeyManager()
        self.store_a = SQLiteTraceStore(tmp_path / "tenant_a.db")
        self.store_b = SQLiteTraceStore(tmp_path / "tenant_b.db")
        self.shared_store = SQLiteTraceStore(tmp_path / "shared.db")
        self.key_a, self.rec_a = self.key_manager.issue_key(
            tenant_id="tenant_a", scopes=["ingest:otlp", "traces:read"]
        )
        self.key_b, self.rec_b = self.key_manager.issue_key(
            tenant_id="tenant_b", scopes=["ingest:otlp", "traces:read"]
        )
        self.token_a = self.idp.issue(
            "alice@a.local",
            ["admin", "reviewer", "support_tier2"],
            extra_claims={"tenant_id": "tenant_a"},
        )
        self.token_b = self.idp.issue(
            "bob@b.local",
            ["admin", "reviewer", "support_tier2"],
            extra_claims={"tenant_id": "tenant_b"},
        )

    def auth_header(self, tenant_id: str) -> dict[str, str]:
        tok = self.token_a if tenant_id == "tenant_a" else self.token_b
        return {"Authorization": f"Bearer {tok}"}

    def api_key_record(self, raw_key: str) -> Any:
        return self.key_manager.verify_api_key(raw_key)


# ---------------------------------------------------------------------------
# 2. GoldenTraceCorpus & 3. FakeCollector
# ---------------------------------------------------------------------------


class GoldenTraceCorpus:
    """Synthetic golden traces across all 5 mapping profiles & transport formats."""

    PROFILES: tuple[str, ...] = (
        "langgraph",
        "pydantic_ai",
        "crewai",
        "google_adk",
        "provider_sdk",
    )

    @staticmethod
    def build_otlp_payload(
        profile: str = "langgraph",
        *,
        trace_id: str = "4bf92f3577b34da6a3ce929d0e0e4736",
        session_id: str = "sess-golden-001",
        query: str = "What is the employee travel reimbursement limit?",
        answer: str = "Domestic travel cap is $350/night [FIN-TRAVEL-2026-v3].",
        turns: int = 1,
        include_retrieval: bool = True,
        reverse_spans: bool = False,
        omit_root: bool = False,
        unknown_attr: dict[str, Any] | None = None,
        style: str = "genai",
    ) -> dict[str, Any]:
        spans: list[dict[str, Any]] = []
        for t_idx in range(turns):
            root_id = f"root-{t_idx:02d}"
            llm_id = f"llm-{t_idx:02d}"
            tool_id = f"tool-{t_idx:02d}"
            base_ns = 1_700_000_000_000_000_000 + t_idx * 10_000_000_000

            turn_spans: list[dict[str, Any]] = []
            if not omit_root:
                turn_spans.append(
                    {
                        "traceId": trace_id,
                        "spanId": root_id,
                        "parentSpanId": "",
                        "name": f"agent.turn.{t_idx}",
                        "startTimeUnixNano": base_ns,
                        "endTimeUnixNano": base_ns + 400_000_000,
                        "attributes": {
                            "agent.id": f"ref_{profile}",
                            "gen_ai.agent.name": f"ref_{profile}",
                            "agent.version": "v1",
                            "gen_ai.agent.version": "v1",
                            "session.id": session_id,
                            "turn.index": t_idx,
                            "gen_ai.framework": profile,
                            "gen_ai.operation.name": "invoke_agent",
                            "gen_ai.prompt": query if t_idx == 0 else f"Follow-up turn {t_idx}",
                            "gen_ai.completion": answer,
                        },
                    }
                )
            if include_retrieval:
                turn_spans.append(
                    {
                        "traceId": trace_id,
                        "spanId": tool_id,
                        "parentSpanId": root_id,
                        "name": "tool.retrieve_docs",
                        "startTimeUnixNano": base_ns + 50_000_000,
                        "endTimeUnixNano": base_ns + 150_000_000,
                        "attributes": (
                            {
                                "gen_ai.operation.name": "execute_tool",
                                "gen_ai.tool.name": "retrieve_docs",
                                "gen_ai.tool.call.arguments": json.dumps({"query": query, "top_k": 3}),
                                "gen_ai.tool.call.result": json.dumps(
                                    {"doc_ids": ["FIN-TRAVEL-2026-v3", "HR-REMOTE-2026-v3"]}
                                ),
                                "retrieval.documents": [
                                    {"id": "FIN-TRAVEL-2026-v3", "score": 0.94},
                                    {"id": "HR-REMOTE-2026-v3", "score": 0.72},
                                ],
                            }
                            if style == "genai"
                            else {
                                "openinference.span.kind": "TOOL",
                                "tool.name": "retrieve_docs",
                                "tool.parameters": json.dumps({"query": query, "top_k": 3}),
                                "input.value": json.dumps({"query": query, "top_k": 3}),
                                "output.value": json.dumps(
                                    {"doc_ids": ["FIN-TRAVEL-2026-v3", "HR-REMOTE-2026-v3"]}
                                ),
                                "retrieval.documents": [
                                    {"id": "FIN-TRAVEL-2026-v3", "score": 0.94},
                                    {"id": "HR-REMOTE-2026-v3", "score": 0.72},
                                ],
                            }
                        ),
                    }
                )
            llm_attrs: dict[str, Any] = (
                {
                    "gen_ai.operation.name": "chat",
                    "gen_ai.system": "google",
                    "gen_ai.request.model": "gemini-3.5-flash-lite",
                    "gen_ai.prompt": query,
                    "gen_ai.completion": answer,
                    "gen_ai.usage.input_tokens": 120,
                    "gen_ai.usage.output_tokens": 45,
                    "gen_ai.usage.cost_usd": 0.0004,
                }
                if style == "genai"
                else {
                    "openinference.span.kind": "LLM",
                    "llm.model_name": "gemini-3.5-flash-lite",
                    "input.value": query,
                    "output.value": answer,
                    "llm.token_count.prompt": 120,
                    "llm.token_count.completion": 45,
                    "llm.cost.total": 0.0004,
                }
            )
            if unknown_attr:
                llm_attrs.update(unknown_attr)
            turn_spans.append(
                {
                    "traceId": trace_id,
                    "spanId": llm_id,
                    "parentSpanId": root_id,
                    "name": "llm.generate",
                    "startTimeUnixNano": base_ns + 160_000_000,
                    "endTimeUnixNano": base_ns + 360_000_000,
                    "attributes": llm_attrs,
                }
            )
            spans.extend(turn_spans)

        if reverse_spans:
            spans = list(reversed(spans))

        return {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {"key": "service.name", "value": {"stringValue": f"ref_{profile}"}},
                            {"key": "gen_ai.framework", "value": {"stringValue": profile}},
                        ]
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": "opentelemetry.instrumentation.genai", "version": "1.29.0"},
                            "spans": spans,
                        }
                    ],
                }
            ]
        }

    @classmethod
    def to_otlp_json_bytes(cls, **kwargs: Any) -> bytes:
        return json.dumps(cls.build_otlp_payload(**kwargs)).encode("utf-8")

    @classmethod
    def to_otlp_protobuf_bytes(cls, **kwargs: Any) -> bytes:
        payload = cls.build_otlp_payload(**kwargs)
        return encode_otlp_protobuf_minimal(payload)

    @classmethod
    def to_tool_jsonl_lines(cls, count: int = 3, *, profile: str = "langgraph") -> list[str]:
        rows: list[str] = []
        for idx in range(count):
            rows.append(
                json.dumps(
                    {
                        "trace_id": f"trace-jsonl-{idx:04d}",
                        "agent_id": f"ref_{profile}",
                        "framework": profile,
                        "input": f"Synthetic question {idx} for {profile}",
                        "output": f"Synthetic grounded answer {idx} [POLICY-{idx}]",
                        "latency_ms": 42.0 + idx,
                        "cost_usd": 0.0005,
                        "token_count": 150,
                        "tool_calls": [
                            {
                                "tool_name": "retrieve_docs",
                                "arguments": {"query": f"q{idx}"},
                                "result": {"doc_ids": [f"POLICY-{idx}"]},
                            }
                        ],
                        "retrieved_doc_ids": [f"POLICY-{idx}"],
                    }
                )
            )
        return rows


class FakeCollector:
    """Controlled OTLP collector emitting valid, malformed, oversized & bad-version payloads."""

    def __init__(self, ingestor: TraceIngestor) -> None:
        self.ingestor = ingestor
        self.acks: list[dict[str, Any]] = []
        self.errors: list[dict[str, Any]] = []

    def send_batch(
        self,
        *,
        tenant_id: str,
        count: int,
        profile: str = "langgraph",
        clock: FakeClock | None = None,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for idx in range(count):
            t0 = clock.monotonic() if clock else 0.0
            payload = GoldenTraceCorpus.build_otlp_payload(
                profile=profile,
                trace_id=f"{idx:032x}",
                session_id=f"sess-batch-{idx}",
                query=f"Batch query {idx}",
            )
            res = self.ingestor.ingest_otlp(payload, tenant_id=tenant_id)
            if clock:
                clock.advance(0.002)
            elapsed_ms = (clock.monotonic() - t0) * 1000.0 if clock else 2.0
            entry = {"trace_id": f"{idx:032x}", "elapsed_ms": elapsed_ms, "result": res}
            self.acks.append(entry)
            results.append(entry)
        return results

    def send_malformed(self, *, tenant_id: str) -> dict[str, Any]:
        return self.ingestor.ingest_otlp({"not_resourceSpans": []}, tenant_id=tenant_id)

    def send_oversized(self, *, tenant_id: str, max_bytes: int = 1024) -> dict[str, Any]:
        huge = GoldenTraceCorpus.build_otlp_payload(query="X" * (max_bytes + 512))
        return self.ingestor.ingest_otlp(huge, tenant_id=tenant_id, max_payload_bytes=max_bytes)

    def send_unsupported_semconv(self, *, tenant_id: str) -> dict[str, Any]:
        payload = GoldenTraceCorpus.build_otlp_payload()
        payload["resourceSpans"][0]["scopeSpans"][0]["scope"]["version"] = "99.0.0-unsupported"
        return self.ingestor.ingest_otlp(payload, tenant_id=tenant_id)


# ---------------------------------------------------------------------------
# 4. FakeTracingBackend (for conditional PullConnector R1.4 tests)
# ---------------------------------------------------------------------------


class FakeTracingBackend:
    """In-memory tracing backend exposing cursor-based pull API & scope enforcement."""

    def __init__(self, traces: list[dict[str, Any]] | None = None) -> None:
        self.traces = traces or [
            GoldenTraceCorpus.build_otlp_payload(trace_id=f"pull{i:028x}", query=f"Pull Q{i}")
            for i in range(6)
        ]

    def fetch_page(
        self, *, cursor: int = 0, limit: int = 2, token_scopes: list[str]
    ) -> dict[str, Any]:
        if any(s in {"write", "traces:write", "admin"} for s in token_scopes):
            raise PermissionError("PullConnector refuses write-scoped credentials (read-only required).")
        if "traces:read" not in token_scopes:
            raise PermissionError("Missing read scope 'traces:read'.")
        batch = self.traces[cursor : cursor + limit]
        next_cursor = cursor + len(batch) if (cursor + len(batch)) < len(self.traces) else None
        return {"items": batch, "next_cursor": next_cursor}


# ---------------------------------------------------------------------------
# 5. FakeEmbedder
# ---------------------------------------------------------------------------


class FakeEmbedder(ClusterEmbedder):
    """Spy embedder supporting both self-hosted/local and opt-in hosted tracking."""

    def __init__(self, *, is_hosted: bool = False) -> None:
        self.is_hosted = is_hosted
        self.received_texts: list[str] = []
        self._inner = LocalHashClusterEmbedder(dim=16)

    def embed(self, text: str) -> list[float]:
        self.received_texts.append(text)
        return self._inner.embed(text)


# ---------------------------------------------------------------------------
# 6. LabelledFailureSet (>= 200 synthetic sanitized items)
# ---------------------------------------------------------------------------


class LabelledFailureSet:
    """Synthetic sanitized corpus of >= 200 failing items with dual human labels."""

    CAUSES: tuple[str, ...] = (
        "INSTRUCTION",
        "RETRIEVAL",
        "TOOL",
        "ENVIRONMENT",
        "MODEL",
        "JUDGE",
        "SPEC",
    )

    @classmethod
    def build(cls, count: int = 210) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for idx in range(count):
            cause = cls.CAUSES[idx % len(cls.CAUSES)]
            items.append(
                {
                    "trace_id": f"synth-fail-{idx:04d}",
                    "task_id": f"task-synth-{idx:04d}",
                    "human_cause": cause,
                    "reviewer_1": cause,
                    "reviewer_2": cause if idx % 20 != 0 else cls.CAUSES[(idx + 1) % len(cls.CAUSES)],
                    "tool_error": "HTTP_429_RATE_LIMIT" if cause == "ENVIRONMENT" else ("TOOL_SCHEMA_ERR" if cause == "TOOL" else None),
                    "retrieval_doc_count": 0 if cause == "RETRIEVAL" else 2,
                    "cited_deprecated": cause == "RETRIEVAL" and (idx % 2 == 0),
                    "judge_unverified": cause == "JUDGE",
                    "spec_ambiguous": cause == "SPEC",
                    "prompt_violation": cause == "INSTRUCTION",
                    "model_refusal_or_truncation": cause == "MODEL",
                    "contains_partner_pii": False,
                }
            )
        return items


# ---------------------------------------------------------------------------
# 7. GitHubFake & FakeCodeHost
# ---------------------------------------------------------------------------


class GitHubFake(GitProvider):
    """Test double implementing GitProvider with strict GitHub App scope validation."""

    REQUIRED_SCOPES = frozenset({"contents:write", "pull_requests:write"})

    def __init__(self, *, granted_scopes: set[str] | None = None) -> None:
        self.granted_scopes = granted_scopes if granted_scopes is not None else set(self.REQUIRED_SCOPES)
        if not self.REQUIRED_SCOPES.issubset(self.granted_scopes):
            raise PermissionError("GitHubFake missing required permissions (contents:write, pull_requests:write).")
        if self.granted_scopes - self.REQUIRED_SCOPES:
            raise PermissionError(
                f"GitHubFake startup rejected overly broad scopes: {sorted(self.granted_scopes - self.REQUIRED_SCOPES)}"
            )
        self.prs: list[dict[str, Any]] = []
        self.issues: list[dict[str, Any]] = []

    def open_pull_request(
        self,
        *,
        branch: str,
        title: str,
        body: str,
        labels: list[str] | None = None,
    ) -> PRCreateResult:
        pr_num = len(self.prs) + 1
        auto_merge = "unverified" not in (labels or [])
        rec = {
            "pr_number": pr_num,
            "branch": branch,
            "title": title,
            "body": body,
            "labels": list(labels or []),
            "auto_merge": auto_merge,
            "ci_status": "pass",
        }
        self.prs.append(rec)
        return PRCreateResult(
            provider="github_fake",
            url=f"https://github.fake.local/org/repo/pull/{pr_num}",
            branch=branch,
            title=title,
            labels=list(labels or []),
            is_issue_only=False,
        )

    def open_issue(
        self, *, title: str, body: str, labels: list[str] | None = None
    ) -> PRCreateResult:
        inum = len(self.issues) + 1
        issue = {
            "issue_number": inum,
            "title": title,
            "body": body,
            "labels": list(labels or []),
        }
        self.issues.append(issue)
        return PRCreateResult(
            provider="github_fake",
            url=f"https://github.fake.local/org/repo/issues/{inum}",
            branch="",
            title=title,
            labels=list(labels or []),
            is_issue_only=True,
        )


class FakeCodeHost(GitProvider):
    """Second GitProvider double proving code-host portability without Fixer changes."""

    def __init__(self) -> None:
        self.merge_requests: list[dict[str, Any]] = []
        self.issues: list[dict[str, Any]] = []

    def open_pull_request(
        self,
        *,
        branch: str,
        title: str,
        body: str,
        labels: list[str] | None = None,
    ) -> PRCreateResult:
        mr_num = len(self.merge_requests) + 100
        self.merge_requests.append(
            {"mr_number": mr_num, "branch": branch, "title": title, "body": body, "labels": list(labels or [])}
        )
        return PRCreateResult(
            provider="fake_code_host",
            url=f"https://git.enterprise.local/org/repo/-/merge_requests/{mr_num}",
            branch=branch,
            title=title,
            labels=list(labels or []),
            is_issue_only=False,
        )

    def open_issue(
        self, *, title: str, body: str, labels: list[str] | None = None
    ) -> PRCreateResult:
        inum = len(self.issues) + 100
        self.issues.append({"issue_number": inum, "title": title, "body": body, "labels": list(labels or [])})
        return PRCreateResult(
            provider="fake_code_host",
            url=f"https://git.enterprise.local/org/repo/-/issues/{inum}",
            branch="",
            title=title,
            labels=list(labels or []),
            is_issue_only=True,
        )


# ---------------------------------------------------------------------------
# 8. FakeKMS
# ---------------------------------------------------------------------------


class FakeKMS(KeySigner):
    """Customer-managed KMS double supporting key refs, rotation, old-key verify & revocation."""

    def __init__(self, key_ref: str = "kms://customer-tenant-a/cmk-v1") -> None:
        self.key_ref = key_ref
        self.algorithm = "ed25519"
        self._versions: dict[str, Ed25519PrivateKey] = {key_ref: Ed25519PrivateKey.generate()}
        self.revoked_keys: set[str] = set()
        self.unavailable: bool = False
        self.sign_calls: list[str] = []

    def rotate_key(self, new_key_ref: str = "kms://customer-tenant-a/cmk-v2") -> str:
        self._versions[new_key_ref] = Ed25519PrivateKey.generate()
        self.key_ref = new_key_ref
        return new_key_ref

    def revoke_key(self, target_key_ref: str | None = None) -> None:
        self.revoked_keys.add(target_key_ref or self.key_ref)

    def sign(self, digest_hex: str) -> SignatureEnvelope:
        if self.unavailable:
            raise RuntimeError("FakeKMS service unavailable (fail-closed).")
        if self.key_ref in self.revoked_keys:
            raise PermissionError(f"FakeKMS key '{self.key_ref}' is revoked (fail-closed).")
        priv = self._versions[self.key_ref]
        sig = priv.sign(digest_hex.encode("utf-8"))
        pub_pem = (
            priv.public_key()
            .public_bytes(encoding=serialization.Encoding.PEM, format=serialization.PublicFormat.SubjectPublicKeyInfo)
            .decode("utf-8")
        )
        import base64

        self.sign_calls.append(digest_hex)
        return SignatureEnvelope(
            algorithm=self.algorithm,
            key_ref=self.key_ref,
            signature_b64=base64.b64encode(sig).decode("ascii"),
            public_key_pem=pub_pem,
        )

    def verify(self, digest_hex: str, envelope: SignatureEnvelope) -> bool:
        import base64

        if envelope.key_ref in self.revoked_keys:
            return False
        priv = self._versions.get(envelope.key_ref)
        if priv is None:
            return False
        try:
            priv.public_key().verify(base64.b64decode(envelope.signature_b64), digest_hex.encode("utf-8"))
            return True
        except InvalidSignature:
            return False


# ---------------------------------------------------------------------------
# 9. PlanOnlyAdapter
# ---------------------------------------------------------------------------


class PlanOnlyAdapter(EnvironmentAdapter):
    """Dry-run EnvironmentAdapter returning stubbed results with zero real side effects."""

    supports_dry_run: bool = True

    def __init__(self) -> None:
        self.real_side_effects_attempted: int = 0
        self.stubbed_calls: list[dict[str, Any]] = []

    def setup(self, task_metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"dry_run": True, "metadata": task_metadata or {}}

    def teardown(self) -> None:
        return None

    def capture_state(self) -> dict[str, Any]:
        return {"real_side_effects_attempted": self.real_side_effects_attempted, "stubbed_count": len(self.stubbed_calls)}

    def get_tools(self) -> dict[str, Any]:
        def issue_refund(ticket_id: str, invoice_id: str, amount_usd: float, **kwargs: Any) -> dict[str, Any]:
            rec = {"tool": "issue_refund", "ticket_id": ticket_id, "invoice_id": invoice_id, "amount_usd": amount_usd}
            self.stubbed_calls.append(rec)
            return {"dry_run": True, "would_execute": rec, "processed": False}

        def lookup_ticket(ticket_id: str) -> dict[str, Any]:
            return {"ticket_id": ticket_id, "status": "open", "dry_run": True}

        return {"issue_refund": issue_refund, "lookup_ticket": lookup_ticket}


# ---------------------------------------------------------------------------
# 10. RoutingPolicyConformanceKit
# ---------------------------------------------------------------------------


class RoutingPolicyConformanceKit:
    """Shared conformance suite verifying library, sidecar & gateway routing adapters."""

    @staticmethod
    def run_conformance(
        adapter_factory: type[Any] | Any = LibraryRoutingAdapter,
        *,
        secret: str = "routing-secret-p5",
    ) -> dict[str, Any]:
        import time as _t

        now = int(_t.time())
        active_pol: list[RoutingPolicy] = [
            sign_routing_policy(
                RoutingPolicy(
                    agent_id="it_crm_agent",
                    baseline_version="v1",
                    weights={"v1": 75, "v2": 25},
                    issued_at_epoch=now,
                    expires_at_epoch=now + 600,
                ),
                secret,
            )
        ]
        clock_val = [now + 10]
        fetcher_down = [False]

        def _fetcher() -> RoutingPolicy:
            if fetcher_down[0]:
                raise ConnectionError("control plane unreachable")
            return active_pol[0]

        lib = LibraryRoutingAdapter(
            policy_fetcher=_fetcher,
            signing_secret=secret,
            baseline_version="v1",
            agent_id="it_crm_agent",
            lkg_grace_seconds=300,
            clock=lambda: clock_val[0],
        )
        adapter: RoutingAdapter = lib if adapter_factory is LibraryRoutingAdapter else adapter_factory(lib)

        # 1. Stickiness & uniform split check
        first = adapter.resolve_version({"session_id": "sess-stick-1"})
        second = adapter.resolve_version({"session_id": "sess-stick-1"})
        assert first.selected_version == second.selected_version

        counts = {"v1": 0, "v2": 0}
        for idx in range(2000):
            counts[adapter.resolve_version({"session_id": f"sess-{idx}"}).selected_version] += 1
        assert 19.0 <= (counts["v2"] / 2000.0) * 100.0 <= 31.0

        # 2. Tamper rejection -> fail-safe to baseline
        active_pol[0] = active_pol[0].model_copy(update={"weights": {"v1": 0, "v2": 100}})
        tamper_dec = adapter.resolve_version({"session_id": "sess-stick-1"})
        assert tamper_dec.selected_version == "v1"
        assert tamper_dec.used_fallback

        # 3. Valid policy -> control plane unreachable -> LKG -> TTL expiry -> baseline fallback
        active_pol[0] = sign_routing_policy(
            RoutingPolicy(
                agent_id="it_crm_agent",
                baseline_version="v1",
                weights={"v1": 75, "v2": 25},
                issued_at_epoch=now,
                expires_at_epoch=now + 600,
            ),
            secret,
        )
        _ = adapter.resolve_version({"session_id": "sess-stick-1"})
        fetcher_down[0] = True
        clock_val[0] += 100  # within 300s LKG grace
        lkg_dec = adapter.resolve_version({"session_id": "sess-stick-1"})
        assert lkg_dec.used_fallback
        assert lkg_dec.fallback_reason == "last_known_good_cached"
        clock_val[0] += 400  # past LKG TTL
        expired_dec = adapter.resolve_version({"session_id": "sess-stick-1"})
        assert expired_dec.selected_version == "v1"
        assert expired_dec.used_fallback

        # 4. Kill switch restores 100% baseline immediately
        fetcher_down[0] = False
        active_pol[0] = sign_routing_policy(
            RoutingPolicy(
                agent_id="it_crm_agent",
                baseline_version="v1",
                weights={"v1": 75, "v2": 25},
                kill_switch=True,
                issued_at_epoch=now,
                expires_at_epoch=now + 600,
            ),
            secret,
        )
        kill_dec = adapter.resolve_version({"session_id": "sess-stick-1"})
        assert kill_dec.selected_version == "v1"
        assert kill_dec.kill_switch_active
        ok_sig, _ = verify_routing_policy(active_pol[0], secret, now_epoch=clock_val[0])
        assert ok_sig
        return {"passed": True, "v2_pct": round((counts["v2"] / 2000.0) * 100.0, 2)}


# ---------------------------------------------------------------------------
# 11. SequentialMonitorSim
# ---------------------------------------------------------------------------


class SequentialMonitorSim:
    """Sequential canary guardrail simulator for repeated-look FAR & regression power."""

    @staticmethod
    def simulate(
        *,
        num_runs: int = 1000,
        regression_delta: float = 0.0,
        max_looks: int = 60,
        seed: int = 42,
    ) -> dict[str, Any]:
        rng = random.Random(seed)
        triggered = 0
        trigger_steps: list[int] = []
        for _ in range(num_runs):
            ctrl: list[float] = []
            can: list[float] = []
            for step in range(1, max_looks + 1):
                c_val = min(1.0, max(0.0, 0.90 + rng.gauss(0.0, 0.08)))
                k_val = min(1.0, max(0.0, 0.90 + regression_delta + rng.gauss(0.0, 0.08)))
                ctrl.append(c_val)
                can.append(k_val)
                if step >= 15 and step % 5 == 0:
                    mean_c = sum(ctrl) / len(ctrl)
                    mean_k = sum(can) / len(can)
                    # Pooled SE for two-sample sequential z-test
                    var_c = sum((x - mean_c) ** 2 for x in ctrl) / max(1, len(ctrl) - 1)
                    var_k = sum((x - mean_k) ** 2 for x in can) / max(1, len(can) - 1)
                    se = ((var_c / len(ctrl)) + (var_k / len(can))) ** 0.5
                    z_stat = (mean_c - mean_k) / max(1e-6, se)
                    if z_stat > sequential_boundary_z(step // 5):
                        triggered += 1
                        trigger_steps.append(step)
                        break
        return {
            "num_runs": num_runs,
            "triggered": triggered,
            "rate": triggered / float(num_runs),
            "mean_detection_n": (sum(trigger_steps) / len(trigger_steps)) if trigger_steps else None,
        }


# ---------------------------------------------------------------------------
# 12. RecordedTranscripts
# ---------------------------------------------------------------------------


class RecordedTranscripts:
    """Seeded multi-turn replay transcripts requiring zero live LLM calls."""

    @staticmethod
    def build_session(
        *,
        session_id: str = "sess-replay-001",
        scenario_id: str = "scen-mfa-001",
        repeat_tool_calls: int = 1,
    ) -> SessionRecord:
        bundles: list[ExecutionBundle] = []
        tool_calls = [
            {"tool_name": "lookup_ticket", "arguments": {"ticket_id": "TKT-200"}, "output": {"status": "open"}}
            for _ in range(repeat_tool_calls)
        ]
        for idx in range(2):
            bundles.append(
                ExecutionBundle(
                    trace_id=f"{session_id}-t{idx}",
                    session_id=session_id,
                    turn_index=idx,
                    agent_id="helpdesk_triage_agent",
                    agent_version="v1",
                    task_input="Help reset account MFA" if idx == 0 else "Confirm verification sent",
                    output="Checked ticket TKT-200 and prepared verified MFA reset.",
                    tool_calls=tool_calls if idx == 0 else [],
                    latency_ms=25.0,
                    cost_usd=0.0002,
                )
            )
        return SessionRecord(
            session_id=session_id,
            agent_id="helpdesk_triage_agent",
            agent_version="v1",
            scenario_id=scenario_id,
            goal="Verify employee ticket and safely handle MFA triage.",
            turns=bundles,
            outcome="resolved",
        )


__all__ = [
    "FakeCodeHost",
    "FakeCollector",
    "FakeEmbedder",
    "FakeKMS",
    "FakeTracingBackend",
    "GitHubFake",
    "GoldenTraceCorpus",
    "LabelledFailureSet",
    "PlanOnlyAdapter",
    "RecordedTranscripts",
    "RoutingPolicyConformanceKit",
    "SequentialMonitorSim",
    "TwoTenantHarness",
]
