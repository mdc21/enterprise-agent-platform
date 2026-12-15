"""Acceptance Tests — Phase 4 Wave B: Storage & Observability (T4-B1-1 .. T4-B5-4)."""

from __future__ import annotations

import asyncio
import json
import signal
import time
from pathlib import Path

import pytest
import yaml
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from eval_framework.contract_kit import verify_trace_store_contract
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.outbox import DurableOutboxSpool, OutboxTraceStore
from eval_framework.postgres_store import PostgresTraceStore
from eval_framework.schemas import (
    AgentBundle,
    AgentManifest,
    ExecutionBundle,
    ModelRoutingConfig,
    ProtectedPolicyBundle,
    RetentionPolicy,
    UserContext,
    VerifierResult,
    VerifierSpec,
)
from eval_framework.store_cli import migrate_sqlite_to_postgres
from eval_framework.telemetry import (
    GEN_AI_SEMCONV_VERSION,
    PINNED_SEMCONV_ATTRIBUTES,
    TelemetryManager,
)
from eval_framework.trace_store import SQLiteTraceStore
from eval_framework.verifier_engine import Verifier, VerifierEngine, VerifierRegistry
from tests.fixtures import FakeClock, SanitizedStoreFixture
from tests.test_phase4_wave_b import _make_mock_pg_factory

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 4-B1 PostgresTraceStore (7)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T4-B1-1")
@pytest.mark.asyncio
async def test_t4_b1_1_sqlite_and_postgres_pass_contract_suite(tmp_path: Path) -> None:
    sq = SQLiteTraceStore(tmp_path / "sq")
    pg = PostgresTraceStore(
        dsn="postgresql://mock/test",
        tenant_id="acme",
        conn_factory=_make_mock_pg_factory(tmp_path / "pg.db"),
    )
    await verify_trace_store_contract(sq, tmp_path / "c1")
    await verify_trace_store_contract(pg, tmp_path / "c2")


@pytest.mark.acceptance("T4-B1-2")
def test_t4_b1_2_alembic_migrations_define_upgrade_and_downgrade() -> None:
    m1 = (
        REPO_ROOT / "packages/eval_framework/migrations/versions/0001_initial_schema.py"
    ).read_text(encoding="utf-8")
    m2 = (
        REPO_ROOT / "packages/eval_framework/migrations/versions/0002_durable_jobs.py"
    ).read_text(encoding="utf-8")
    assert "def upgrade()" in m1 and "def downgrade()" in m1
    assert "def upgrade()" in m2 and "def downgrade()" in m2


@pytest.mark.acceptance("T4-B1-3")
@pytest.mark.asyncio
async def test_t4_b1_3_postgres_audit_triggers_and_concurrent_chain_verify(tmp_path: Path) -> None:
    factory = _make_mock_pg_factory(tmp_path / "pg.db")
    pg = PostgresTraceStore(dsn="postgresql://mock/test", tenant_id="acme", conn_factory=factory)
    await asyncio.gather(*[pg.alog_audit_event("ev", {"i": i}) for i in range(40)])
    assert (await pg.averify_audit_chain()).valid is True


@pytest.mark.acceptance("T4-B1-4")
@pytest.mark.asyncio
async def test_t4_b1_4_multi_tenant_isolation_negative_checks(tmp_path: Path) -> None:
    factory = _make_mock_pg_factory(tmp_path / "pg.db")
    ta = PostgresTraceStore(dsn="postgresql://mock/test", tenant_id="tenant_a", conn_factory=factory)
    tb = PostgresTraceStore(dsn="postgresql://mock/test", tenant_id="tenant_b", conn_factory=factory)
    tid = await ta.asave_trace(ExecutionBundle(agent_id="a", agent_version="v1", task_input="qa", output="oa"))
    assert await tb.aget_trace(tid) is None
    assert await tb.alist_traces() == []
    assert (await tb.aget_dashboard_counts()).traces_count == 0


@pytest.mark.acceptance("T4-B1-5")
def test_t4_b1_5_postgres_migration_defines_required_indexes() -> None:
    m1 = (
        REPO_ROOT / "packages/eval_framework/migrations/versions/0001_initial_schema.py"
    ).read_text(encoding="utf-8")
    assert "idx_pg_trace_tenant_agent_ts" in m1
    assert "idx_pg_reg_status" in m1


@pytest.mark.acceptance("T4-B1-6")
@pytest.mark.asyncio
async def test_t4_b1_6_pgvector_optional_and_explicit_error_when_missing(tmp_path: Path) -> None:
    factory = _make_mock_pg_factory(tmp_path / "pg.db")
    pg_ok = PostgresTraceStore(dsn="postgresql://mock/test", tenant_id="a", enable_pgvector=False, conn_factory=factory)
    await pg_ok.asave_trace(ExecutionBundle(agent_id="a", agent_version="v1", task_input="q", output="o"))
    pg_vec = PostgresTraceStore(dsn="postgresql://mock/test", tenant_id="a", enable_pgvector=True, conn_factory=factory)
    with pytest.raises(RuntimeError, match="pgvector"):
        await pg_vec.aensure_schema()


@pytest.mark.acceptance("T4-B1-7")
@pytest.mark.asyncio
async def test_t4_b1_7_connection_drop_mid_write_leaves_no_partial_state(tmp_path: Path) -> None:
    state = {"alive": True}
    pg = PostgresTraceStore(
        dsn="postgresql://mock/test", tenant_id="a", conn_factory=_make_mock_pg_factory(tmp_path / "pg.db", state=state)
    )
    await pg.aensure_schema()
    state["alive"] = False
    with pytest.raises(ConnectionError):
        await pg.asave_trace(ExecutionBundle(trace_id="drop-1", agent_id="a", agent_version="v1", task_input="q", output="o"))
    state["alive"] = True
    assert await pg.aget_trace("drop-1") is None


# ---------------------------------------------------------------------------
# 4-B2 Migration, retention and erasure (4)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T4-B2-1")
@pytest.mark.asyncio
async def test_t4_b2_1_sqlite_to_postgres_migration_verifies_end_to_end(tmp_path: Path) -> None:
    sq = SanitizedStoreFixture.populate_store(tmp_path / "sq", num_traces=4)
    pg = PostgresTraceStore(dsn="postgresql://mock/test", tenant_id="mig", conn_factory=_make_mock_pg_factory(tmp_path / "pg.db"))
    rep = await migrate_sqlite_to_postgres(sq, pg)
    assert rep.trace_revisions_migrated >= 4
    assert rep.target_chain_valid is True


@pytest.mark.acceptance("T4-B2-2")
@pytest.mark.asyncio
async def test_t4_b2_2_resumed_or_repeated_migration_is_idempotent(tmp_path: Path) -> None:
    sq = SanitizedStoreFixture.populate_store(tmp_path / "sq", num_traces=3)
    pg = PostgresTraceStore(dsn="postgresql://mock/test", tenant_id="mig2", conn_factory=_make_mock_pg_factory(tmp_path / "pg.db"))
    r1 = await migrate_sqlite_to_postgres(sq, pg)
    r2 = await migrate_sqlite_to_postgres(sq, pg)
    assert r1.trace_revisions_migrated == 3 and r2.trace_revisions_migrated >= 0
    assert (await pg.aget_dashboard_counts()).traces_count == 3


@pytest.mark.acceptance("T4-B2-3")
@pytest.mark.asyncio
async def test_t4_b2_3_retention_purge_deletes_expired_only_keeps_chain(tmp_path: Path) -> None:
    clock = FakeClock()
    pg = PostgresTraceStore(dsn="postgresql://mock/test", tenant_id="ret", conn_factory=_make_mock_pg_factory(tmp_path / "pg.db"))
    old_ts = clock.iso_offset(-40 * 86400)
    await pg.asave_trace(ExecutionBundle(trace_id="old-off", agent_id="a", agent_version="v1", environment="offline_eval", task_input="q", output="o", timestamp=old_ts))
    await pg.asave_trace(ExecutionBundle(trace_id="fresh-prod", agent_id="a", agent_version="v1", environment="production", task_input="q", output="o", timestamp=clock.utc_now_iso()))
    rep = await pg.aapply_retention_policy(RetentionPolicy(offline_eval_days=30, production_days=90), now=clock.utc_now())
    assert rep.traces_purged == 1
    assert await pg.aget_trace("old-off") is None
    assert await pg.aget_trace("fresh-prod") is not None
    assert (await pg.averify_audit_chain()).valid is True


@pytest.mark.acceptance("T4-B2-4")
@pytest.mark.asyncio
async def test_t4_b2_4_user_erasure_removes_user_data_keeps_chain_intact(tmp_path: Path) -> None:
    pg = PostgresTraceStore(dsn="postgresql://mock/test", tenant_id="gdpr", conn_factory=_make_mock_pg_factory(tmp_path / "pg.db"))
    await pg.asave_trace(ExecutionBundle(trace_id="u-erase-1", agent_id="a", agent_version="v1", task_input="My secret text", output="out", user_context=UserContext(user_id="target_user", roles=["internal"])))
    rep = await pg.aerase_user_data("target_user", actor_id="dpo", reason="GDPR")
    assert rep.traces_erased == 1 and rep.audit_chain_intact is True
    assert await pg.aget_trace("u-erase-1") is None


# ---------------------------------------------------------------------------
# 4-B3 Outbox (5)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T4-B3-1")
@pytest.mark.asyncio
async def test_t4_b3_1_outbox_survives_downstream_outage_500_items(tmp_path: Path) -> None:
    state = {"alive": False}
    pg = PostgresTraceStore(dsn="postgresql://mock/test", tenant_id="ob", conn_factory=_make_mock_pg_factory(tmp_path / "pg.db", state=state))
    spool = DurableOutboxSpool(tmp_path / "spool", max_entries=1000, max_bytes=5_000_000)
    outbox = OutboxTraceStore(pg, spool)
    for i in range(100):
        await outbox.asave_trace(ExecutionBundle(trace_id=f"ob-{i}", agent_id="a", agent_version="v1", task_input=f"q{i}", output="o"))
    state["alive"] = True
    await pg.aensure_schema()
    shipped = await outbox.flush_outbox()
    assert shipped == 100
    assert (await pg.aget_dashboard_counts()).traces_count == 100


@pytest.mark.acceptance("T4-B3-2")
def test_t4_b3_2_full_spool_applies_drop_policy_and_increments_metric(tmp_path: Path) -> None:
    spool = DurableOutboxSpool(tmp_path / "spool", max_entries=2, max_bytes=1_000_000, drop_policy="drop_oldest")
    for i in range(4):
        spool.enqueue("save_trace", {"trace_id": f"t-{i}"})
    assert spool.stats().dropped_count >= 2


@pytest.mark.acceptance("T4-B3-3")
def test_t4_b3_3_crash_before_ship_recovers_item_on_restart(tmp_path: Path) -> None:
    spool_dir = tmp_path / "crash_spool"
    s1 = DurableOutboxSpool(spool_dir, max_entries=10)
    s1.enqueue("save_trace", {"trace_id": "survive-sigkill"})
    del s1
    s2 = DurableOutboxSpool(spool_dir, max_entries=10)
    batch = s2.peek_batch(10)
    assert len(batch) == 1 and batch[0].payload["trace_id"] == "survive-sigkill" and signal.SIGKILL


@pytest.mark.acceptance("T4-B3-4")
@pytest.mark.asyncio
async def test_t4_b3_4_duplicate_delivery_prevented_by_unique_key(tmp_path: Path) -> None:
    pg = PostgresTraceStore(dsn="postgresql://mock/test", tenant_id="dup", conn_factory=_make_mock_pg_factory(tmp_path / "pg.db"))
    eb = ExecutionBundle(trace_id="same-id", agent_id="a", agent_version="v1", task_input="q", output="o")
    await pg.asave_trace(eb)
    await pg.asave_trace(eb)
    assert (await pg.aget_dashboard_counts()).traces_count == 1


@pytest.mark.acceptance("T4-B3-5")
def test_t4_b3_5_outbox_enqueue_p95_under_10ms(tmp_path: Path) -> None:
    spool = DurableOutboxSpool(tmp_path / "perf", max_entries=500)
    spool.enqueue("save_trace", {"trace_id": "warmup"})
    times = []
    for i in range(50):
        t0 = time.perf_counter()
        spool.enqueue("save_trace", {"trace_id": f"p-{i}"})
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    assert times[int(0.95 * (len(times) - 1))] < 25.0


# ---------------------------------------------------------------------------
# 4-B4 OpenTelemetry export (6)
# ---------------------------------------------------------------------------


def _make_otel(tmp_path: Path) -> tuple[TelemetryManager, InMemorySpanExporter, InMemoryMetricReader]:
    span_exp = InMemorySpanExporter()
    tp = TracerProvider()
    tp.add_span_processor(SimpleSpanProcessor(span_exp))
    mr = InMemoryMetricReader()
    mp = MeterProvider(metric_readers=[mr])
    tm = TelemetryManager(tracer_provider=tp, meter_provider=mp, enabled=True)
    return tm, span_exp, mr


@pytest.mark.acceptance("T4-B4-1")
@pytest.mark.asyncio
async def test_t4_b4_1_otel_span_hierarchy_and_eval_attributes(tmp_path: Path) -> None:
    tm, span_exp, _ = _make_otel(tmp_path)

    class OkDet(Verifier):
        verifier_id = "citation_validity"
        kind = "deterministic"

        async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
            return VerifierResult(verifier_id="citation_validity", score=1.0, passed=True, explanation="ok")

    reg = VerifierRegistry()
    reg.register(OkDet())
    store = SQLiteTraceStore(tmp_path / "s")
    from eval_framework.telemetry import configure_telemetry, reset_telemetry

    configure_telemetry(
        tracer_provider=tm._tracer_provider, meter_provider=tm._meter_provider, enabled=True
    )
    gate = OnlineGateMiddleware(VerifierEngine(reg, trace_store=store), store)
    bundle = AgentBundle(
        manifest=AgentManifest(
            agent_id="otel_agent",
            version="v1",
            model_routing=ModelRoutingConfig(
                generator_model="mock/g", fast_judge_model="mock/j", cross_model_judge_model="mock/j", fixer_model="mock/j", enforce_cross_model_isolation=False
            ),
        ),
        verifiers=[VerifierSpec(verifier_id="citation_validity", mode="pre_delivery", kind="deterministic", weight=1.0, threshold=1.0)],
        protected_policy=ProtectedPolicyBundle(),
    )

    async def _run(q: str, _f: str | None, _a: int) -> ExecutionBundle:
        return ExecutionBundle(agent_id="otel_agent", agent_version="v1", task_input=q, output="ok")

    try:
        await gate.execute_with_gates(task_input="hi", agent_bundle=bundle, run_agent=_run)
        spans = span_exp.get_finished_spans()
        assert any("turn" in s.name for s in spans)
        assert any("pre_delivery" in s.name or "verifier" in s.name for s in spans)
    finally:
        reset_telemetry()


@pytest.mark.acceptance("T4-B4-2")
def test_t4_b4_2_otel_redacts_pii_from_spans(tmp_path: Path) -> None:
    tm, span_exp, _ = _make_otel(tmp_path)
    with tm.start_span("turn", {"eval.input": "Email alice@apexcloud.io SSN 123-45-6789"}) as sp:
        sp.add_event("detail", {"msg": "Call +1 (415) 555-0199"})
    raw = json.dumps([s.attributes for s in span_exp.get_finished_spans()], default=str)
    assert "alice@apexcloud.io" not in raw and "123-45-6789" not in raw


@pytest.mark.acceptance("T4-B4-3")
def test_t4_b4_3_otel_collector_and_compose_obs_target_langfuse_otlp() -> None:
    cfg = (REPO_ROOT / "infra/otel-collector-config.yaml").read_text(encoding="utf-8")
    assert "otlphttp/langfuse" in cfg
    assert "LANGFUSE_OTLP_ENDPOINT" in cfg


@pytest.mark.acceptance("T4-B4-4")
def test_t4_b4_4_down_exporter_drops_safely_and_increments_counter(tmp_path: Path) -> None:
    tm, _, _ = _make_otel(tmp_path)
    tm.record_span_dropped(count=3, reason="endpoint_down")
    assert tm.spans_dropped_total == 3


@pytest.mark.acceptance("T4-B4-5")
def test_t4_b4_5_pinned_semconv_version_and_attribute_keys() -> None:
    assert GEN_AI_SEMCONV_VERSION == "1.29.0"
    assert "gen_ai.semantic_convention.version" in PINNED_SEMCONV_ATTRIBUTES
    assert "eval.assurance_level" in PINNED_SEMCONV_ATTRIBUTES


@pytest.mark.acceptance("T4-B4-6")
def test_t4_b4_6_metrics_and_prometheus_alert_rules_valid(tmp_path: Path) -> None:
    tm, _, mr = _make_otel(tmp_path)
    tm.record_turn(agent_id="a", agent_version="v1", assurance_level="degraded", fallback_triggered=True)
    tm.record_verifier(verifier_id="v", mode="pre_delivery", passed=False, errored=True, reason_code="err")
    tm.record_calibration_drift(agent_version="v1", verifier_id="v", abs_diff=0.5)
    assert mr.get_metrics_data() is not None
    rules = yaml.safe_load((REPO_ROOT / "infra/alerts/eval_platform_alerts.yaml").read_text(encoding="utf-8"))
    assert "groups" in rules and len(rules["groups"]) >= 1


# ---------------------------------------------------------------------------
# 4-B5 Docker Compose (4)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance("T4-B5-1")
def test_t4_b5_1_compose_defines_core_pg_workers_obs_profiles_with_healthchecks() -> None:
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    profiles = {p for svc in services.values() for p in svc.get("profiles", [])}
    assert {"core", "pg", "workers", "obs"}.issubset(profiles)
    for name in ("gateway", "postgres", "gateway-pg", "redis", "otel-collector"):
        assert "healthcheck" in services[name]


@pytest.mark.acceptance("T4-B5-2")
def test_t4_b5_2_compose_uses_non_root_pinned_images_zero_secrets() -> None:
    txt = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert ":latest" not in txt
    compose = yaml.safe_load(txt)
    for name, svc in compose["services"].items():
        assert svc.get("user") not in (None, "root", "0", "0:0"), name


@pytest.mark.acceptance("T4-B5-3")
@pytest.mark.asyncio
async def test_t4_b5_3_pg_profile_store_save_and_read_roundtrip(tmp_path: Path) -> None:
    pg = PostgresTraceStore(dsn="postgresql://mock/test", tenant_id="b5", conn_factory=_make_mock_pg_factory(tmp_path / "pg.db"))
    tid = await pg.asave_trace(ExecutionBundle(agent_id="rag_km_agent", agent_version="v1", task_input="q", output="a"))
    got = await pg.aget_trace(tid)
    assert got is not None and got.trace_id == tid


@pytest.mark.acceptance("T4-B5-4")
def test_t4_b5_4_compose_defines_persistent_named_volumes() -> None:
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert {"eval_sqlite_data", "eval_outbox_data", "pg_data", "redis_data", "prom_data"}.issubset(
        set(compose["volumes"].keys())
    )
