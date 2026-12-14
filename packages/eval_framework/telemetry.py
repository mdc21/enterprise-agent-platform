"""OpenTelemetry Tracing & Metrics Exporter with Mandatory PII Redaction (Phase 4 Wave B — B4).

Guarantees Design Decisions #1, #5, and #7:
- **Zero-infra default**: When `OTEL_EXPORTER_OTLP_ENDPOINT` is unset and no custom
  `TracerProvider` is provided, tracing/metrics are zero-overhead no-ops.
- **OTel is the export standard**: Langfuse, Grafana Tempo, Datadog, Honeycomb, and local
  OTel Collectors all ingest standard OTLP spans & metrics via `OTEL_EXPORTER_OTLP_ENDPOINT`
  and `OTEL_EXPORTER_OTLP_HEADERS`.
- **Pinned GenAI Semantic Conventions**: `GEN_AI_SEMCONV_VERSION = "1.29.0"` attached to
  the OTel Resource schema URL and every emitted span (`gen_ai.semantic_convention.version`).
- **Redact before egress**: Every span attribute and event is passed through `PIIRedactor`
  inside `RedactingSpanProxy` before touching the OTel SDK — raw PII can never be exported.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from eval_framework.pii_redactor import PIIRedactor

logger = logging.getLogger(__name__)

GEN_AI_SEMCONV_VERSION = "1.29.0"
GEN_AI_SCHEMA_URL = f"https://opentelemetry.io/schemas/{GEN_AI_SEMCONV_VERSION}"
MAX_ATTR_CHARS = 2048
PINNED_SEMCONV_ATTRIBUTES: tuple[str, ...] = (
    "gen_ai.semantic_convention.version",
    "gen_ai.system",
    "gen_ai.request.model",
    "gen_ai.usage.total_tokens",
    "eval.trace_id",
    "eval.agent_id",
    "eval.agent_version",
    "eval.bundle_digest",
    "eval.assurance_level",
    "eval.score",
    "eval.passed",
    "eval.verifier_id",
)


def _parse_otlp_headers(raw: str) -> dict[str, str]:
    """Parse standard W3C/OTLP `k=v,k2=v2` header string into a dict."""
    headers: dict[str, str] = {}
    for pair in raw.split(","):
        item = pair.strip()
        if not item or "=" not in item:
            continue
        k, v = item.split("=", 1)
        headers[k.strip()] = v.strip()
    return headers


class RedactingSpanProxy:
    """Wrapper around an OTel span that scrubs ALL attributes & events with PIIRedactor."""

    def __init__(self, span: Any | None, redactor: PIIRedactor) -> None:
        self._span = span
        self._redactor = redactor

    def _sanitize(self, value: Any) -> str | int | float | bool | list[str]:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value
        if isinstance(value, str):
            redacted, _ = self._redactor.redact_text(value)
            return redacted[:MAX_ATTR_CHARS]
        if isinstance(value, (list, tuple)):
            out: list[str] = []
            for item in value:
                redacted, _ = self._redactor.redact_text(str(item))
                out.append(redacted[:MAX_ATTR_CHARS])
            return out
        raw = json.dumps(value, default=str)
        redacted, _ = self._redactor.redact_text(raw)
        return redacted[:MAX_ATTR_CHARS]

    def set_attribute(self, key: str, value: Any) -> None:
        if self._span is None or value is None:
            return
        self._span.set_attribute(key, self._sanitize(value))

    def set_attributes(self, attrs: dict[str, Any]) -> None:
        if self._span is None:
            return
        for k, v in attrs.items():
            if v is not None:
                self.set_attribute(k, v)

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        if self._span is None:
            return
        safe_attrs = (
            {k: self._sanitize(v) for k, v in attributes.items() if v is not None}
            if attributes
            else {}
        )
        self._span.add_event(name, attributes=safe_attrs)

    def record_error(self, exc: BaseException) -> None:
        if self._span is None:
            return
        msg, _ = self._redactor.redact_text(str(exc))
        self.set_attribute("error.type", type(exc).__name__)
        self.set_attribute("error.message", msg)
        try:
            from opentelemetry.trace import Status, StatusCode

            self._span.set_status(Status(StatusCode.ERROR, msg[:256]))
        except Exception as status_exc:  # noqa: BLE001
            logger.debug("OTel span status update skipped: %s", status_exc)


class TelemetryManager:
    """Manages OTel tracer, meter, OTLP export, and PII-redacted GenAI instrumentation."""

    def __init__(
        self,
        *,
        service_name: str = "enterprise-agent-platform",
        tracer_provider: Any | None = None,
        meter_provider: Any | None = None,
        redactor: PIIRedactor | None = None,
        enabled: bool | None = None,
    ) -> None:
        self.service_name = service_name
        self.redactor = redactor or PIIRedactor()
        self.semconv_version = GEN_AI_SEMCONV_VERSION
        self._tracer_provider = tracer_provider
        self._meter_provider = meter_provider
        self._tracer: Any | None = None
        self._meter: Any | None = None
        self._owned_providers = False

        # Metric instruments
        self._turns_counter: Any | None = None
        self._degraded_counter: Any | None = None
        self._verifiers_counter: Any | None = None
        self._verifier_errors_counter: Any | None = None
        self._calibration_drift_hist: Any | None = None
        self._outbox_dropped_counter: Any | None = None
        self._spans_dropped_counter: Any | None = None
        self._judge_unverified_counter: Any | None = None
        self._hitl_latency_hist: Any | None = None
        self.spans_dropped_total: int = 0

        otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
        should_enable = (
            enabled
            if enabled is not None
            else (
                tracer_provider is not None
                or meter_provider is not None
                or bool(otlp_endpoint)
            )
        )
        self.enabled = should_enable
        if should_enable:
            self._init_otel(otlp_endpoint=otlp_endpoint)

    def _init_otel(self, *, otlp_endpoint: str) -> None:
        try:
            from opentelemetry.sdk.metrics import MeterProvider
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
        except ImportError:
            logger.info(
                "opentelemetry-sdk not installed; OTel export disabled (install with "
                "`pip install 'eval-framework[otel]'`)."
            )
            self.enabled = False
            return

        resource = Resource.create(
            {
                "service.name": os.getenv("OTEL_SERVICE_NAME", self.service_name),
                "gen_ai.semantic_convention.version": GEN_AI_SEMCONV_VERSION,
            },
            schema_url=GEN_AI_SCHEMA_URL,
        )

        if self._tracer_provider is None:
            tp = TracerProvider(resource=resource)
            if otlp_endpoint:
                self._attach_otlp_span_exporter(tp, otlp_endpoint)
            self._tracer_provider = tp
            self._owned_providers = True

        if self._meter_provider is None:
            readers = []
            if otlp_endpoint:
                reader = self._build_otlp_metric_reader(otlp_endpoint)
                if reader is not None:
                    readers.append(reader)
            self._meter_provider = MeterProvider(resource=resource, metric_readers=readers)
            self._owned_providers = True

        self._tracer = self._tracer_provider.get_tracer(
            "eval_framework",
            instrumenting_library_version="0.2.0",
            schema_url=GEN_AI_SCHEMA_URL,
        )
        self._meter = self._meter_provider.get_meter(
            "eval_framework",
            version="0.2.0",
            schema_url=GEN_AI_SCHEMA_URL,
        )

        self._turns_counter = self._meter.create_counter(
            name="eval.turns.total",
            description="Total agent turns evaluated by OnlineGateMiddleware.",
            unit="1",
        )
        self._degraded_counter = self._meter.create_counter(
            name="eval.degraded_assurance.total",
            description="Agent turns completed with degraded or failed_closed assurance.",
            unit="1",
        )
        self._verifiers_counter = self._meter.create_counter(
            name="eval.verifiers.total",
            description="Total verifier evaluations executed.",
            unit="1",
        )
        self._verifier_errors_counter = self._meter.create_counter(
            name="eval.verifier.errors.total",
            description="Total verifier errors and timeouts.",
            unit="1",
        )
        self._calibration_drift_hist = self._meter.create_histogram(
            name="eval.calibration.drift.mae",
            description="Mean absolute error between human reviewer and AI judge scores.",
            unit="1",
        )
        self._outbox_dropped_counter = self._meter.create_counter(
            name="eval.outbox.dropped.total",
            description="Total outbox spool entries dropped due to capacity limits.",
            unit="1",
        )
        self._spans_dropped_counter = self._meter.create_counter(
            name="eval.otel.spans_dropped.total",
            description="Total OTel spans dropped due to unreachable exporter endpoint.",
            unit="1",
        )
        self._judge_unverified_counter = self._meter.create_counter(
            name="eval.calibration.judge_unverified.total",
            description="Count of verifier transitions to judge_unverified status.",
            unit="1",
        )
        self._hitl_latency_hist = self._meter.create_histogram(
            name="eval.hitl.approval_latency_seconds",
            description="Elapsed seconds between HITL approval creation and decision.",
            unit="s",
        )

    @staticmethod
    def _attach_otlp_span_exporter(tracer_provider: Any, endpoint: str) -> None:
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        headers = _parse_otlp_headers(os.getenv("OTEL_EXPORTER_OTLP_HEADERS", ""))
        protocol = os.getenv("OTEL_EXPORTER_OTLP_PROTOCOL", "grpc").strip().lower()
        exporter: Any | None = None
        if protocol.startswith("http"):
            try:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                    OTLPSpanExporter as HttpSpanExporter,
                )

                traces_url = endpoint.rstrip("/")
                if not traces_url.endswith("/v1/traces"):
                    traces_url = f"{traces_url}/v1/traces"
                exporter = HttpSpanExporter(endpoint=traces_url, headers=headers or None)
            except ImportError:
                logger.warning("OTLP HTTP trace exporter not installed; trying gRPC.")
        if exporter is None:
            try:
                from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                    OTLPSpanExporter as GrpcSpanExporter,
                )

                exporter = GrpcSpanExporter(endpoint=endpoint, headers=headers or None)
            except ImportError:
                logger.warning("OTLP gRPC trace exporter not installed; spans will not be exported.")
                return
        tracer_provider.add_span_processor(BatchSpanProcessor(exporter))

    @staticmethod
    def _build_otlp_metric_reader(endpoint: str) -> Any | None:
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

        headers = _parse_otlp_headers(os.getenv("OTEL_EXPORTER_OTLP_HEADERS", ""))
        try:
            from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
                OTLPMetricExporter,
            )

            return PeriodicExportingMetricReader(
                OTLPMetricExporter(endpoint=endpoint, headers=headers or None)
            )
        except ImportError:
            return None

    @contextmanager
    def start_span(
        self,
        name: str,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[RedactingSpanProxy]:
        """Open a PII-redacting span tagged with the pinned GenAI semconv version."""
        if not self.enabled or self._tracer is None:
            yield RedactingSpanProxy(None, self.redactor)
            return

        with self._tracer.start_as_current_span(name) as raw_span:
            proxy = RedactingSpanProxy(raw_span, self.redactor)
            proxy.set_attribute("gen_ai.semantic_convention.version", GEN_AI_SEMCONV_VERSION)
            if attributes:
                proxy.set_attributes(attributes)
            try:
                yield proxy
            except BaseException as exc:
                proxy.record_error(exc)
                raise

    # ------------------------------------------------------------------
    # Metrics helpers (alertable in Prometheus / Langfuse / OTel)
    # ------------------------------------------------------------------

    def record_turn(
        self,
        *,
        agent_id: str,
        agent_version: str,
        assurance_level: str,
        fallback_triggered: bool,
    ) -> None:
        if not self.enabled:
            return
        attrs = {
            "eval.agent_id": agent_id,
            "eval.agent_version": agent_version,
            "eval.assurance_level": assurance_level,
            "eval.fallback_triggered": str(fallback_triggered).lower(),
        }
        if self._turns_counter is not None:
            self._turns_counter.add(1, attrs)
        if assurance_level != "full" and self._degraded_counter is not None:
            self._degraded_counter.add(
                1,
                {
                    "eval.agent_id": agent_id,
                    "eval.agent_version": agent_version,
                    "eval.assurance_level": assurance_level,
                },
            )

    def record_verifier(
        self,
        *,
        verifier_id: str,
        mode: str,
        passed: bool,
        errored: bool,
        reason_code: str,
    ) -> None:
        if not self.enabled:
            return
        if self._verifiers_counter is not None:
            self._verifiers_counter.add(
                1,
                {
                    "eval.verifier_id": verifier_id,
                    "eval.verifier_mode": mode,
                    "eval.passed": str(passed).lower(),
                    "eval.errored": str(errored).lower(),
                },
            )
        if errored and self._verifier_errors_counter is not None:
            self._verifier_errors_counter.add(
                1,
                {
                    "eval.verifier_id": verifier_id,
                    "eval.verifier_mode": mode,
                    "eval.reason_code": reason_code,
                },
            )

    def record_calibration_drift(
        self,
        *,
        agent_version: str,
        verifier_id: str,
        abs_diff: float,
    ) -> None:
        if not self.enabled or self._calibration_drift_hist is None:
            return
        self._calibration_drift_hist.record(
            float(abs_diff),
            {
                "eval.agent_version": agent_version,
                "eval.verifier_id": verifier_id,
            },
        )

    def record_outbox_drop(self, *, count: int, policy: str, reason: str) -> None:
        if not self.enabled or self._outbox_dropped_counter is None:
            return
        self._outbox_dropped_counter.add(
            int(count),
            {"eval.outbox_policy": policy, "eval.outbox_reason": reason},
        )

    def record_span_dropped(self, *, count: int = 1, reason: str = "exporter_unavailable") -> None:
        self.spans_dropped_total += int(count)
        if not self.enabled or self._spans_dropped_counter is None:
            return
        self._spans_dropped_counter.add(int(count), {"eval.otel.drop_reason": reason})

    def record_judge_unverified(
        self, *, agent_version: str, verifier_id: str, reason: str = ""
    ) -> None:
        if not self.enabled or self._judge_unverified_counter is None:
            return
        self._judge_unverified_counter.add(
            1,
            {
                "eval.agent_version": agent_version,
                "eval.verifier_id": verifier_id,
                "eval.reason": reason[:120],
            },
        )

    def record_hitl_decision_latency(
        self, *, tool_name: str, status: str, latency_seconds: float
    ) -> None:
        if not self.enabled or self._hitl_latency_hist is None:
            return
        self._hitl_latency_hist.record(
            max(0.0, float(latency_seconds)),
            {"eval.tool_name": tool_name, "eval.approval_status": status},
        )

    def shutdown(self) -> None:
        if not self._owned_providers:
            return
        if self._tracer_provider is not None and hasattr(self._tracer_provider, "shutdown"):
            self._tracer_provider.shutdown()
        if self._meter_provider is not None and hasattr(self._meter_provider, "shutdown"):
            self._meter_provider.shutdown()


_GLOBAL_TELEMETRY: TelemetryManager | None = None


def get_telemetry() -> TelemetryManager:
    """Return the process-wide TelemetryManager (lazy zero-infra default)."""
    global _GLOBAL_TELEMETRY
    if _GLOBAL_TELEMETRY is None:
        _GLOBAL_TELEMETRY = TelemetryManager()
    return _GLOBAL_TELEMETRY


def configure_telemetry(
    *,
    service_name: str = "enterprise-agent-platform",
    tracer_provider: Any | None = None,
    meter_provider: Any | None = None,
    redactor: PIIRedactor | None = None,
    enabled: bool | None = None,
) -> TelemetryManager:
    """Replace the global TelemetryManager (e.g. at startup or in tests)."""
    global _GLOBAL_TELEMETRY
    _GLOBAL_TELEMETRY = TelemetryManager(
        service_name=service_name,
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        redactor=redactor,
        enabled=enabled,
    )
    return _GLOBAL_TELEMETRY


def reset_telemetry() -> None:
    """Reset the global TelemetryManager back to lazy default."""
    global _GLOBAL_TELEMETRY
    if _GLOBAL_TELEMETRY is not None:
        _GLOBAL_TELEMETRY.shutdown()
    _GLOBAL_TELEMETRY = None
