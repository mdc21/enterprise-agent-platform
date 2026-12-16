"""Shared acceptance test infrastructure (Appendix C)."""

from tests.fixtures.audit_verifier import AuditChainVerifier, SanitizedStoreFixture
from tests.fixtures.fake_clock import FakeClock, SeededRng
from tests.fixtures.fake_idp import FakeIdP
from tests.fixtures.gateways import (
    CassetteGateway,
    CassetteMissError,
    FaultInjectingGateway,
    ScriptedGateway,
)
from tests.fixtures.phase5 import (
    FakeCodeHost,
    FakeCollector,
    FakeEmbedder,
    FakeKMS,
    FakeTracingBackend,
    GitHubFake,
    GoldenTraceCorpus,
    LabelledFailureSet,
    PlanOnlyAdapter,
    RecordedTranscripts,
    RoutingPolicyConformanceKit,
    SequentialMonitorSim,
    TwoTenantHarness,
)
from tests.fixtures.stateful_crm import StatefulMockCRM

__all__ = [
    "AuditChainVerifier",
    "CassetteGateway",
    "CassetteMissError",
    "FakeClock",
    "FakeCodeHost",
    "FakeCollector",
    "FakeEmbedder",
    "FakeIdP",
    "FakeKMS",
    "FakeTracingBackend",
    "FaultInjectingGateway",
    "GitHubFake",
    "GoldenTraceCorpus",
    "LabelledFailureSet",
    "PlanOnlyAdapter",
    "RecordedTranscripts",
    "RoutingPolicyConformanceKit",
    "SanitizedStoreFixture",
    "ScriptedGateway",
    "SeededRng",
    "SequentialMonitorSim",
    "StatefulMockCRM",
    "TwoTenantHarness",
]
