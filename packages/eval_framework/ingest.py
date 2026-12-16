"""Trace Ingestion, OTLP Decoder, Declarative YAML Mapping & Capability Ladder (Phase 5 WS1).

Implements Requirements R1.1–R1.10:
- Authenticated OTLP HTTP/JSON & protobuf decoding pinned to GenAI SemConv 1.29.0.
- Mandatory ingress boundary PII redaction & per-tenant attribute allow-list BEFORE persistence.
- Zero-code YAML mapping profiles (LangGraph, PydanticAI, CrewAI, Google ADK, OpenAI GenAI SDK).
- Domain artifact lifting, budgeted sampling, idempotent upserts by source_trace_id.
- Exported trace file importer (OTLP JSON / JSONL / pb) recording source file SHA-256 digest.
- Real trace -> RegressionCandidate converter & L0–L4 capability reporter.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from eval_framework.llm_gateway import estimate_cost_usd, parse_model_spec
from eval_framework.pii_redactor import PIIRedactor
from eval_framework.schemas import (
    AgentCapabilityReport,
    CapabilityLevel,
    ExecutionBundle,
    IngestFidelityReport,
    RegressionCandidate,
    ToolCallRecord,
    TrajectoryStep,
    UserContext,
    utc_now_iso,
)
from eval_framework.telemetry import GEN_AI_SEMCONV_VERSION
from eval_framework.trace_store import TraceStore

DEFAULT_PROFILES_DIR = Path(__file__).resolve().parent / "profiles"
SUPPORTED_SEMCONV_VERSIONS: frozenset[str] = frozenset({GEN_AI_SEMCONV_VERSION})

PINNED_GENAI_ATTRIBUTE_KEYS: frozenset[str] = frozenset(
    {
        "gen_ai.system",
        "gen_ai.operation.name",
        "gen_ai.request.model",
        "gen_ai.agent.name",
        "gen_ai.agent.version",
        "gen_ai.conversation.id",
        "gen_ai.prompt",
        "gen_ai.completion",
        "gen_ai.input.messages",
        "gen_ai.output.messages",
        "gen_ai.usage.input_tokens",
        "gen_ai.usage.output_tokens",
        "gen_ai.usage.prompt_tokens",
        "gen_ai.usage.completion_tokens",
        "gen_ai.usage.cost_usd",
        "gen_ai.tool.name",
        "gen_ai.tool.call.arguments",
        "gen_ai.tool.call.result",
        "gen_ai.tool.arguments",
        "gen_ai.tool.result",
    }
)

PINNED_OPENINFERENCE_ATTRIBUTE_KEYS: frozenset[str] = frozenset(
    {
        "openinference.span.kind",
        "llm.model_name",
        "llm.token_count.prompt",
        "llm.token_count.completion",
        "llm.cost.total",
        "input.value",
        "output.value",
        "tool.name",
        "tool.parameters",
        "retrieval.documents",
    }
)

REQUIRED_BUNDLE_FIELDS: tuple[str, ...] = (
    "agent_id",
    "task_input",
    "output",
)


class TraceIngestValidationError(ValueError):
    """Structured OTLP / file ingest validation failure with stable error_code (R1.1)."""

    def __init__(self, error_code: str, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.status_code = status_code


# ---------------------------------------------------------------------------
# Mapping Profile Schema & Loader (R1.3)
# ---------------------------------------------------------------------------


class ArtifactLiftRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_key: str
    source_attributes: list[str] = Field(default_factory=list)

    @field_validator("target_key")
    @classmethod
    def _non_empty_key(cls, v: str) -> str:
        if not v or not v.strip() or " " in v.strip():
            raise ValueError(f"Invalid artifact target_key path '{v}'.")
        return v.strip()


class MappingProfile(BaseModel):
    """Declarative YAML profile converting framework spans into ExecutionBundle (zero code)."""

    model_config = ConfigDict(extra="forbid")

    profile_name: str
    profile_version: str = "1.0"
    semconv_version: str = GEN_AI_SEMCONV_VERSION
    framework_match: dict[str, list[str]] = Field(default_factory=dict)
    span_kinds: dict[str, dict[str, dict[str, list[str]]]] = Field(default_factory=dict)
    fields: dict[str, list[str]] = Field(default_factory=dict)
    artifact_rules: list[ArtifactLiftRule] = Field(default_factory=list)

    @field_validator("fields")
    @classmethod
    def _validate_field_paths(cls, v: dict[str, list[str]]) -> dict[str, list[str]]:
        for field_name, paths in v.items():
            if not paths:
                raise ValueError(f"Empty path list for field '{field_name}'.")
            for p in paths:
                if not isinstance(p, str) or not p.strip() or ".." in p or p.startswith("."):
                    raise ValueError(f"Invalid attribute path '{p}' in field '{field_name}'.")
        return v


def load_mapping_profiles(profiles_dir: Path | str | None = None) -> dict[str, MappingProfile]:
    """Load and validate all YAML mapping profiles from `profiles/`."""
    root = Path(profiles_dir) if profiles_dir is not None else DEFAULT_PROFILES_DIR
    loaded: dict[str, MappingProfile] = {}
    if not root.exists():
        return loaded
    for yaml_path in sorted(root.glob("*.yaml")):
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        prof = MappingProfile.model_validate(raw)
        if prof.semconv_version != GEN_AI_SEMCONV_VERSION:
            raise ValueError(
                f"Profile '{prof.profile_name}' pins semconv '{prof.semconv_version}', "
                f"expected '{GEN_AI_SEMCONV_VERSION}' (R1.1)."
            )
        loaded[prof.profile_name] = prof
    return loaded


def select_mapping_profile_with_match(
    spans: list[dict[str, Any]],
    profiles: dict[str, MappingProfile],
    *,
    preferred_profile: str | None = None,
) -> tuple[MappingProfile, bool]:
    """Match incoming spans to the best declarative YAML mapping profile and report match status."""
    if preferred_profile and preferred_profile in profiles:
        return profiles[preferred_profile], True

    scope_names = {
        str(s.get("scope_name", "")).lower()
        for s in spans
        if s.get("scope_name")
    }
    all_attr_keys: set[str] = set()
    for s in spans:
        all_attr_keys.update(str(k) for k in s.get("attributes", {}))

    best_score = 0
    best_prof: MappingProfile | None = None
    for prof in profiles.values():
        score = 0
        for prefix in prof.framework_match.get("scope_prefixes", []):
            p_low = prefix.lower()
            if any(sn.startswith(p_low) or p_low in sn for sn in scope_names):
                score += 5
        for attr_key in prof.framework_match.get("span_attributes", []):
            if attr_key in all_attr_keys:
                score += 2
        if score > best_score:
            best_score = score
            best_prof = prof
    if best_prof is not None and best_score > 0:
        return best_prof, True
    fallback = MappingProfile(
        profile_name="generic_fallback",
        profile_version="1.0",
        semconv_version=GEN_AI_SEMCONV_VERSION,
        fields={
            "agent_id": ["gen_ai.agent.name", "service.name", "agent.id", "agent"],
            "agent_version": ["gen_ai.agent.version", "service.version", "agent.version"],
            "session_id": ["gen_ai.conversation.id", "session.id"],
            "task_input": ["gen_ai.prompt", "input.value", "prompt", "input"],
            "output": ["gen_ai.completion", "output.value", "completion", "output"],
            "model_spec": ["gen_ai.request.model", "llm.model_name", "model"],
            "prompt_tokens": ["gen_ai.usage.input_tokens", "llm.token_count.prompt"],
            "completion_tokens": ["gen_ai.usage.output_tokens", "llm.token_count.completion"],
            "cost_usd": ["gen_ai.usage.cost_usd", "llm.cost.total"],
            "tool_name": ["gen_ai.tool.name", "tool.name"],
            "tool_args": ["gen_ai.tool.call.arguments", "tool.parameters", "gen_ai.tool.arguments"],
            "tool_output": ["gen_ai.tool.call.result", "output.value", "gen_ai.tool.result"],
            "tool_error": ["error.message", "exception.message"],
        },
    )
    return fallback, False


def select_mapping_profile(
    spans: list[dict[str, Any]],
    profiles: dict[str, MappingProfile],
    *,
    preferred_profile: str | None = None,
) -> MappingProfile:
    """Backward-compatible helper returning matched MappingProfile."""
    prof, _ = select_mapping_profile_with_match(
        spans, profiles, preferred_profile=preferred_profile
    )
    return prof


# ---------------------------------------------------------------------------
# Lightweight Pure-Python OTLP JSON & Protobuf Decoder (R1.1, R1.2)
# ---------------------------------------------------------------------------


def _otlp_any_value(val: Any) -> Any:
    if not isinstance(val, dict):
        return val
    if "stringValue" in val:
        return str(val["stringValue"])
    if "intValue" in val:
        return int(val["intValue"])
    if "doubleValue" in val:
        return float(val["doubleValue"])
    if "boolValue" in val:
        return bool(val["boolValue"])
    if "arrayValue" in val:
        return [_otlp_any_value(x) for x in val["arrayValue"].get("values", [])]
    if "kvlistValue" in val:
        return {
            str(kv.get("key", "")): _otlp_any_value(kv.get("value"))
            for kv in val["kvlistValue"].get("values", [])
        }
    return val


def _kv_list_to_dict(raw_attrs: Any) -> dict[str, Any]:
    if isinstance(raw_attrs, dict):
        return {str(k): _otlp_any_value(v) for k, v in raw_attrs.items()}
    out: dict[str, Any] = {}
    if isinstance(raw_attrs, list):
        for item in raw_attrs:
            if isinstance(item, dict) and "key" in item:
                out[str(item["key"])] = _otlp_any_value(item.get("value"))
    return out


def _decode_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
    raise ValueError("Truncated varint in protobuf payload.")


def _iter_pb_fields(buf: bytes):
    pos = 0
    while pos < len(buf):
        tag, pos = _decode_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _decode_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:
            val = int.from_bytes(buf[pos : pos + 8], "little")
            pos += 8
            yield field_num, wire_type, val
        elif wire_type == 2:
            length, pos = _decode_varint(buf, pos)
            val = buf[pos : pos + length]
            pos += length
            yield field_num, wire_type, val
        elif wire_type == 5:
            val = int.from_bytes(buf[pos : pos + 4], "little")
            pos += 4
            yield field_num, wire_type, val
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}.")


def _pb_any_value(buf: bytes) -> Any:
    for fnum, wtype, val in _iter_pb_fields(buf):
        if fnum == 1 and wtype == 2:
            return val.decode("utf-8", errors="replace")
        if fnum == 2 and wtype == 0:
            return bool(val)
        if fnum == 3 and wtype == 0:
            return int(val)
        if fnum == 4 and wtype == 1:
            import struct

            return struct.unpack("<d", int(val).to_bytes(8, "little"))[0]
        if fnum == 5 and wtype == 2:
            return [_pb_any_value(sub) for fn, _, sub in _iter_pb_fields(val) if fn == 1]
    return ""


def _pb_kv(buf: bytes) -> tuple[str, Any]:
    key = ""
    value: Any = ""
    for fnum, wtype, val in _iter_pb_fields(buf):
        if fnum == 1 and wtype == 2:
            key = val.decode("utf-8", errors="replace")
        elif fnum == 2 and wtype == 2:
            value = _pb_any_value(val)
    return key, value


def decode_otlp_protobuf(payload: bytes) -> dict[str, Any]:
    """Decode binary OTLP `ExportTraceServiceRequest` into canonical OTLP JSON dict."""
    try:
        from google.protobuf.json_format import MessageToDict  # type: ignore[import-not-found]
        from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (  # type: ignore[import-not-found]
            ExportTraceServiceRequest,
        )

        msg = ExportTraceServiceRequest()
        msg.ParseFromString(payload)
        return MessageToDict(msg, preserving_proto_field_name=False)
    except ImportError:
        pass

    resource_spans: list[dict[str, Any]] = []
    for fnum, wtype, r_bytes in _iter_pb_fields(payload):
        if fnum != 1 or wtype != 2:
            continue
        res_attrs: dict[str, Any] = {}
        scope_spans: list[dict[str, Any]] = []
        for rf, rw, rval in _iter_pb_fields(r_bytes):
            if rf == 1 and rw == 2:
                for af, aw, aval in _iter_pb_fields(rval):
                    if af == 1 and aw == 2:
                        k, v = _pb_kv(aval)
                        if k:
                            res_attrs[k] = v
            elif rf == 2 and rw == 2:
                scope_name = ""
                spans: list[dict[str, Any]] = []
                for sf, sw, sval in _iter_pb_fields(rval):
                    if sf == 1 and sw == 2:
                        for scf, scw, scval in _iter_pb_fields(sval):
                            if scf == 1 and scw == 2:
                                scope_name = scval.decode("utf-8", errors="replace")
                    elif sf == 2 and sw == 2:
                        sp: dict[str, Any] = {"attributes": {}}
                        for spf, spw, spval in _iter_pb_fields(sval):
                            if spf == 1 and spw == 2:
                                sp["traceId"] = spval.hex()
                            elif spf == 2 and spw == 2:
                                sp["spanId"] = spval.hex()
                            elif spf == 4 and spw == 2:
                                sp["parentSpanId"] = spval.hex()
                            elif spf == 5 and spw == 2:
                                sp["name"] = spval.decode("utf-8", errors="replace")
                            elif spf == 7 and spw == 1:
                                sp["startTimeUnixNano"] = int(spval)
                            elif spf == 8 and spw == 1:
                                sp["endTimeUnixNano"] = int(spval)
                            elif spf == 9 and spw == 2:
                                k, v = _pb_kv(spval)
                                if k:
                                    sp["attributes"][k] = v
                            elif spf == 15 and spw == 2:
                                for stf, stw, stval in _iter_pb_fields(spval):
                                    if stf == 3 and stw == 0:
                                        sp["status"] = {"code": int(stval)}
                                    elif stf == 2 and stw == 2:
                                        sp.setdefault("status", {})["message"] = stval.decode(
                                            "utf-8", errors="replace"
                                        )
                        spans.append(sp)
                scope_spans.append({"scope": {"name": scope_name}, "spans": spans})
        resource_spans.append(
            {"resource": {"attributes": res_attrs}, "scopeSpans": scope_spans}
        )
    return {"resourceSpans": resource_spans}


def encode_otlp_protobuf_minimal(otlp_json: dict[str, Any]) -> bytes:
    """Minimal OTLP `ExportTraceServiceRequest` wire encoder for deterministic roundtrip tests."""
    import struct

    def _varint(n: int) -> bytes:
        out = bytearray()
        while True:
            b = n & 0x7F
            n >>= 7
            out.append(b | (0x80 if n else 0))
            if not n:
                return bytes(out)

    def _ld(field_num: int, data: bytes) -> bytes:
        return _varint((field_num << 3) | 2) + _varint(len(data)) + data

    def _kv(k: str, v: Any) -> bytes:
        if isinstance(v, bool):
            av = _varint((2 << 3) | 0) + _varint(1 if v else 0)
        elif isinstance(v, int):
            av = _varint((3 << 3) | 0) + _varint(v)
        elif isinstance(v, float):
            av = _varint((4 << 3) | 1) + struct.pack("<d", v)
        else:
            av = _ld(1, str(v).encode("utf-8"))
        return _ld(1, k.encode("utf-8")) + _ld(2, av)

    root = bytearray()
    for rs in otlp_json.get("resourceSpans", []):
        rs_buf = bytearray()
        res_attrs = _kv_list_to_dict(rs.get("resource", {}).get("attributes", {}))
        res_buf = bytearray()
        for k, v in res_attrs.items():
            res_buf.extend(_ld(1, _kv(k, v)))
        if res_buf:
            rs_buf.extend(_ld(1, bytes(res_buf)))

        for ss in rs.get("scopeSpans", []):
            ss_buf = bytearray()
            sname = str(ss.get("scope", {}).get("name", ""))
            if sname:
                ss_buf.extend(_ld(1, _ld(1, sname.encode("utf-8"))))
            for sp in ss.get("spans", []):
                sp_buf = bytearray()
                tid_hex = str(sp.get("traceId", ""))
                sid_hex = str(sp.get("spanId", ""))
                if tid_hex:
                    try:
                        sp_buf.extend(_ld(1, bytes.fromhex(tid_hex)))
                    except ValueError:
                        sp_buf.extend(_ld(1, hashlib.md5(tid_hex.encode()).digest()))
                if sid_hex:
                    try:
                        sp_buf.extend(_ld(2, bytes.fromhex(sid_hex)))
                    except ValueError:
                        sp_buf.extend(_ld(2, hashlib.md5(sid_hex.encode()).digest()[:8]))
                sp_buf.extend(_ld(5, str(sp.get("name", "span")).encode("utf-8")))
                if sp.get("startTimeUnixNano") is not None:
                    sp_buf.extend(_varint((7 << 3) | 1) + struct.pack("<Q", int(sp["startTimeUnixNano"])))
                if sp.get("endTimeUnixNano") is not None:
                    sp_buf.extend(_varint((8 << 3) | 1) + struct.pack("<Q", int(sp["endTimeUnixNano"])))
                for k, v in _kv_list_to_dict(sp.get("attributes", {})).items():
                    sp_buf.extend(_ld(9, _kv(k, v)))
                ss_buf.extend(_ld(2, bytes(sp_buf)))
            rs_buf.extend(_ld(2, bytes(ss_buf)))
        root.extend(_ld(1, bytes(rs_buf)))
    return bytes(root)


# ---------------------------------------------------------------------------
# Trace Mapping, Ingress Redaction, Sampling & Fidelity Report (R1.2, R1.5–R1.7)
# ---------------------------------------------------------------------------


@dataclass
class SamplingBudgetConfig:
    """Budgeted trace ingestion sampling: 100% failed/flagged, bounded passing (R1.6)."""

    max_passing_full_traces: int = 100
    passing_sample_rate: float = 1.0
    max_total_bytes: int = 25 * 1024 * 1024


@dataclass
class PullConnectorConfig:
    """Conditional read-only pull connector settings (disabled by default per R1.4)."""

    enabled: bool = False
    backend_name: str = "none"


class PullConnector:
    """Minimal read-only cursor pull connector (only enabled after revisit trigger, R1.4)."""

    def __init__(
        self,
        *,
        ingestor: TraceIngestor,
        backend: Any,
        token_scopes: list[str],
        config: PullConnectorConfig | None = None,
    ) -> None:
        cfg = config or PullConnectorConfig(enabled=True, backend_name="custom")
        if not cfg.enabled:
            raise RuntimeError("PullConnector is disabled by default configuration (R1.4).")
        forbidden_write = {"write", "traces:write", "admin", "read_write"}
        bad_scopes = forbidden_write.intersection({s.strip().lower() for s in token_scopes})
        if bad_scopes:
            raise PermissionError(
                f"PullConnector refused to start with write-capable scope(s): {sorted(bad_scopes)}."
            )
        if "traces:read" not in token_scopes:
            raise PermissionError("PullConnector requires explicit read-only 'traces:read' scope.")
        self.ingestor = ingestor
        self.backend = backend
        self.token_scopes = list(token_scopes)
        self.config = cfg
        self.cursor: int = 0
        self.synced_trace_ids: set[str] = set()

    def sync_incremental(
        self,
        *,
        tenant_id: str,
        page_size: int = 2,
        max_pages: int | None = None,
    ) -> dict[str, Any]:
        pages = 0
        ingested = 0
        duplicates = 0
        while max_pages is None or pages < max_pages:
            resp = self.backend.fetch_page(
                cursor=self.cursor, limit=page_size, token_scopes=self.token_scopes
            )
            items = resp.get("items") or []
            for payload in items:
                batch = self.ingestor.ingest_otlp(payload, tenant_id=tenant_id)
                ingested += len(batch.bundles)
                duplicates += batch.skipped_duplicates
                for b in batch.bundles:
                    self.synced_trace_ids.add(b.trace_id)
            pages += 1
            next_c = resp.get("next_cursor")
            if next_c is None:
                self.cursor = self.cursor + len(items)
                break
            self.cursor = int(next_c)
        return {
            "cursor": self.cursor,
            "pages": pages,
            "ingested": ingested,
            "skipped_duplicates": duplicates,
        }


@dataclass
class IngestBatchResult:
    bundles: list[ExecutionBundle] = field(default_factory=list)
    skipped_duplicates: int = 0
    sampled_metadata_only: int = 0
    fidelity: IngestFidelityReport | None = None
    redacted_unmapped: dict[str, dict[str, Any]] = field(default_factory=dict)
    invalid_line_numbers: list[int] = field(default_factory=list)
    last_processed_line: int = 0


def _deterministic_trace_id(tenant_id: str, source_system: str, source_trace_id: str) -> str:
    return str(
        uuid.uuid5(uuid.NAMESPACE_URL, f"{tenant_id}:{source_system}:{source_trace_id}")
    )


def _lookup_first(attrs: dict[str, Any], keys: list[str], default: Any = None) -> tuple[Any, str | None]:
    for key in keys:
        if key in attrs and attrs[key] not in (None, ""):
            return attrs[key], key
    return default, None


def _classify_span(span: dict[str, Any], prof: MappingProfile) -> str:
    attrs = span.get("attributes", {})
    for kind in ("tool_call", "retrieval", "llm_call", "turn_root"):
        spec = prof.span_kinds.get(kind, {}).get("attributes", {})
        for attr_key, allowed_vals in spec.items():
            val = attrs.get(attr_key)
            if val is not None and str(val) in {str(x) for x in allowed_vals}:
                return kind
    name_low = str(span.get("name", "")).lower()
    if "tool" in name_low:
        return "tool_call"
    if "retriev" in name_low:
        return "retrieval"
    if "llm" in name_low or "chat" in name_low:
        return "llm_call"
    return "turn_root"


class TraceIngestor:
    """End-to-end WS1 OTLP / exported-file Trace Ingestion & Fidelity engine."""

    def __init__(
        self,
        *,
        trace_store: TraceStore,
        profiles: dict[str, MappingProfile] | None = None,
        redactor: PIIRedactor | None = None,
        attribute_allow_list_by_tenant: dict[str, set[str]] | None = None,
        sampling: SamplingBudgetConfig | None = None,
        pull_connector_config: PullConnectorConfig | None = None,
        max_payload_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        self.trace_store = trace_store
        self.profiles = profiles if profiles is not None else load_mapping_profiles()
        self.redactor = redactor or PIIRedactor()
        self.attribute_allow_list_by_tenant = dict(attribute_allow_list_by_tenant or {})
        self.sampling = sampling or SamplingBudgetConfig()
        self.pull_connector_config = pull_connector_config or PullConnectorConfig(enabled=False)
        self.max_payload_bytes = max_payload_bytes
        self.rejection_count: int = 0
        self.rejections_by_code: dict[str, int] = {}
        self._last_fidelity_by_source: dict[str, IngestFidelityReport] = {}
        self._imported_retention_records: list[dict[str, Any]] = []

    def _scrub_value(self, value: Any) -> tuple[Any, int]:
        if isinstance(value, str):
            redacted, stats = self.redactor.redact_text(value)
            return redacted, sum(int(v) for v in stats.values())
        if isinstance(value, list):
            total = 0
            out = []
            for item in value:
                r_item, c = self._scrub_value(item)
                total += c
                out.append(r_item)
            return out, total
        if isinstance(value, dict):
            total = 0
            out_dict: dict[str, Any] = {}
            for k, v in value.items():
                r_val, c = self._scrub_value(v)
                total += c
                out_dict[str(k)] = r_val
            return out_dict, total
        return value, 0

    def _flatten_otlp_spans(
        self,
        otlp_payload: dict[str, Any],
        *,
        tenant_id: str,
    ) -> tuple[list[dict[str, Any]], int, int]:
        allow_list = self.attribute_allow_list_by_tenant.get(tenant_id)
        spans_out: list[dict[str, Any]] = []
        total_redactions = 0
        dropped_disallowed = 0

        for rs in otlp_payload.get("resourceSpans", []):
            res_attrs_raw = _kv_list_to_dict(rs.get("resource", {}).get("attributes", {}))
            for ss in rs.get("scopeSpans", []):
                scope_name = str(ss.get("scope", {}).get("name", ""))
                for sp in ss.get("spans", []):
                    raw_attrs = {**res_attrs_raw, **_kv_list_to_dict(sp.get("attributes", {}))}
                    filtered: dict[str, Any] = {}
                    for k, v in raw_attrs.items():
                        if allow_list is not None and k not in allow_list:
                            dropped_disallowed += 1
                            continue
                        clean_v, rc = self._scrub_value(v)
                        total_redactions += rc
                        filtered[k] = clean_v
                    clean_name, n_rc = self._scrub_value(str(sp.get("name", "span")))
                    total_redactions += n_rc
                    status = sp.get("status", {})
                    if isinstance(status, dict) and status.get("message"):
                        clean_msg, m_rc = self._scrub_value(str(status["message"]))
                        total_redactions += m_rc
                        status = {**status, "message": clean_msg}
                    spans_out.append(
                        {
                            "traceId": str(sp.get("traceId") or uuid.uuid4().hex),
                            "spanId": str(sp.get("spanId") or uuid.uuid4().hex[:16]),
                            "parentSpanId": str(sp.get("parentSpanId") or ""),
                            "name": clean_name,
                            "scope_name": scope_name,
                            "startTimeUnixNano": int(sp.get("startTimeUnixNano") or 0),
                            "endTimeUnixNano": int(sp.get("endTimeUnixNano") or 0),
                            "status": status,
                            "attributes": filtered,
                        }
                    )
        return spans_out, total_redactions, dropped_disallowed

    def _map_trace_group(
        self,
        source_tid: str,
        spans: list[dict[str, Any]],
        prof: MappingProfile,
        *,
        tenant_id: str,
        source_file_digest: str | None,
        used_keys_global: set[str],
        turn_suffix: str | None = None,
        profile_matched: bool = True,
        matched_artifact_rules_global: set[str] | None = None,
    ) -> tuple[ExecutionBundle, dict[str, Any], int, int, bool]:
        spans_sorted = sorted(
            spans,
            key=lambda s: (int(s.get("startTimeUnixNano") or 0), str(s.get("spanId", ""))),
        )
        span_id_set = {str(s.get("spanId", "")) for s in spans_sorted}
        has_root_span = any(not str(s.get("parentSpanId") or "").strip() for s in spans_sorted)
        # Missing parent span is also incomplete when every parentSpanId points outside trace
        incomplete = (not has_root_span) or any(
            str(s.get("parentSpanId") or "") not in ("", *span_id_set) for s in spans_sorted
        )
        merged_attrs: dict[str, Any] = {}
        for sp in spans_sorted:
            merged_attrs.update(sp.get("attributes", {}))

        used_keys: set[str] = set()
        agent_id, k = _lookup_first(merged_attrs, prof.fields.get("agent_id", []), "external_agent")
        if k:
            used_keys.add(k)
        agent_version, k = _lookup_first(merged_attrs, prof.fields.get("agent_version", []), "v1")
        if k:
            used_keys.add(k)
        session_id, k = _lookup_first(merged_attrs, prof.fields.get("session_id", []), None)
        if k:
            used_keys.add(k)
        task_input, k = _lookup_first(merged_attrs, prof.fields.get("task_input", []), "")
        if k:
            used_keys.add(k)
        output, k = _lookup_first(merged_attrs, prof.fields.get("output", []), "")
        if k:
            used_keys.add(k)

        req_present = sum(
            1
            for val in (agent_id, task_input, output)
            if val not in (None, "", "external_agent")
        )
        # Count explicit agent_id even if service name matched cleanly
        if "agent_id" in merged_attrs or any(
            ak in merged_attrs for ak in prof.fields.get("agent_id", [])
        ):
            req_present = max(
                req_present,
                sum(1 for val in (agent_id, task_input, output) if val not in (None, "")),
            )

        trajectory: list[TrajectoryStep] = []
        tool_calls: list[ToolCallRecord] = []
        total_prompt_tok = 0
        total_comp_tok = 0
        total_cost = 0.0
        has_failure = False
        min_start: int | None = None
        max_end: int | None = None
        domain_artifacts: dict[str, Any] = {}
        matched_artifact_rules: set[str] = set()
        turn_index_val = int(merged_attrs.get("turn.index", 0) or 0)

        for sp in spans_sorted:
            attrs = sp.get("attributes", {})
            st = int(sp.get("startTimeUnixNano") or 0)
            en = int(sp.get("endTimeUnixNano") or 0)
            if st:
                min_start = st if min_start is None else min(min_start, st)
            if en:
                max_end = en if max_end is None else max(max_end, en)

            status_code = sp.get("status", {}).get("code", 0) if isinstance(sp.get("status"), dict) else 0
            status_msg = sp.get("status", {}).get("message", "") if isinstance(sp.get("status"), dict) else ""
            if status_code == 2 or str(status_code).upper() == "STATUS_CODE_ERROR":
                has_failure = True

            kind = _classify_span(sp, prof)
            for rule in prof.artifact_rules:
                val, rk = _lookup_first(attrs, rule.source_attributes, None)
                if val is not None and rk:
                    used_keys.add(rk)
                    matched_artifact_rules.add(rule.target_key)
                    if isinstance(val, str) and val.startswith(("[", "{")):
                        try:
                            val = json.loads(val)
                        except json.JSONDecodeError:
                            pass
                    domain_artifacts[rule.target_key] = val

            if kind == "llm_call":
                model_spec, mk = _lookup_first(attrs, prof.fields.get("model_spec", []), "unknown")
                if mk:
                    used_keys.add(mk)
                p_tok, pk = _lookup_first(attrs, prof.fields.get("prompt_tokens", []), 0)
                if pk:
                    used_keys.add(pk)
                c_tok, ck = _lookup_first(attrs, prof.fields.get("completion_tokens", []), 0)
                if ck:
                    used_keys.add(ck)
                cost_v, ctk = _lookup_first(attrs, prof.fields.get("cost_usd", []), None)
                if ctk:
                    used_keys.add(ctk)

                p_int = int(p_tok or 0)
                c_int = int(c_tok or 0)
                total_prompt_tok += p_int
                total_comp_tok += c_int
                if cost_v is not None:
                    total_cost += float(cost_v)
                else:
                    prov, _ = parse_model_spec(str(model_spec))
                    total_cost += estimate_cost_usd(prov, p_int, c_int)

                trajectory.append(
                    TrajectoryStep(
                        step_index=len(trajectory),
                        kind="thought",
                        content={
                            "span_id": sp["spanId"],
                            "model": model_spec,
                            "prompt_tokens": p_int,
                            "completion_tokens": c_int,
                        },
                    )
                )
            elif kind == "tool_call":
                t_name, tnk = _lookup_first(attrs, prof.fields.get("tool_name", []), sp.get("name", "tool"))
                if tnk:
                    used_keys.add(tnk)
                t_args, tak = _lookup_first(attrs, prof.fields.get("tool_args", []), {})
                if tak:
                    used_keys.add(tak)
                if isinstance(t_args, str):
                    try:
                        t_args = json.loads(t_args)
                    except json.JSONDecodeError:
                        t_args = {"raw": t_args}
                t_out, tok = _lookup_first(attrs, prof.fields.get("tool_output", []), None)
                if tok:
                    used_keys.add(tok)
                t_err, tek = _lookup_first(attrs, prof.fields.get("tool_error", []), status_msg or None)
                if tek:
                    used_keys.add(tek)
                if t_err:
                    has_failure = True

                lat_ms = round(max(0.0, (en - st) / 1_000_000.0), 2) if st and en >= st else 0.0
                tool_calls.append(
                    ToolCallRecord(
                        tool_name=str(t_name),
                        arguments=dict(t_args) if isinstance(t_args, dict) else {"value": t_args},
                        output=t_out,
                        error=str(t_err) if t_err else None,
                        latency_ms=lat_ms,
                    )
                )
                trajectory.append(
                    TrajectoryStep(
                        step_index=len(trajectory),
                        kind="tool_call",
                        content={"span_id": sp["spanId"], "tool_name": str(t_name)},
                    )
                )

        if output:
            trajectory.append(
                TrajectoryStep(
                    step_index=len(trajectory),
                    kind="final_output",
                    content=str(output),
                )
            )

        total_latency_ms = (
            round(max(0.0, (max_end - min_start) / 1_000_000.0), 2)
            if min_start is not None and max_end is not None and max_end >= min_start
            else 0.0
        )

        # Unmapped attributes stay redacted and recorded
        used_keys_global.update(used_keys)
        known_semantic = used_keys | {
            "openinference.span.kind",
            "gen_ai.operation.name",
            "gen_ai.semantic_convention.version",
            "service.name",
            "service.version",
        }
        unmapped = {k: v for k, v in merged_attrs.items() if k not in known_semantic}

        if matched_artifact_rules_global is not None:
            matched_artifact_rules_global.update(matched_artifact_rules)

        clean_agent_id = str(agent_id).strip() or "external_agent"
        clean_version = str(agent_version).strip() or "v1"
        if not clean_version.startswith("v"):
            clean_version = "v1"
        det_key = f"{source_tid}:{turn_suffix}" if turn_suffix else source_tid
        det_tid = _deterministic_trace_id(tenant_id, prof.profile_name, det_key)

        bundle = ExecutionBundle(
            trace_id=det_tid,
            agent_id=clean_agent_id,
            agent_version=clean_version,
            tenant_id=tenant_id,
            session_id=str(session_id) if session_id else None,
            turn_index=turn_index_val,
            source_system=prof.profile_name,
            source_trace_id=source_tid,
            source_file_digest=source_file_digest,
            environment="production",
            task_input=str(task_input),
            user_context=UserContext(
                user_id=str(merged_attrs.get("user.id", f"tenant:{tenant_id}")),
                roles=["external_trace"],
                attributes={"tenant_id": tenant_id},
            ),
            trajectory=trajectory,
            tool_calls=tool_calls,
            output=str(output),
            domain_artifacts=domain_artifacts,
            metadata={
                "ingested_from": prof.profile_name,
                "semconv_version": prof.semconv_version,
                "source_trace_id": source_tid,
                "span_ids": [s["spanId"] for s in spans_sorted],
                "unmapped_attributes_redacted": unmapped,
                "incomplete": incomplete,
                "unprofiled": not profile_matched,
                "redaction_rules_version": getattr(self.redactor, "RULES_VERSION", "2026.12.1"),
            },
            latency_ms=total_latency_ms,
            token_usage={
                "prompt_tokens": total_prompt_tok,
                "completion_tokens": total_comp_tok,
                "total_tokens": total_prompt_tok + total_comp_tok,
            },
            cost_usd=round(total_cost, 8),
        )
        return bundle, unmapped, req_present, len(REQUIRED_BUNDLE_FIELDS), has_failure

    def _record_rejection(self, error_code: str, message: str, *, status_code: int = 400) -> None:
        self.rejection_count += 1
        self.rejections_by_code[error_code] = self.rejections_by_code.get(error_code, 0) + 1
        raise TraceIngestValidationError(error_code, message, status_code=status_code)

    async def ingest_otlp_payload(
        self,
        raw_payload: bytes | dict[str, Any],
        *,
        tenant_id: str,
        content_type: str = "application/json",
        preferred_profile: str | None = None,
        source_file_digest: str | None = None,
        max_payload_bytes: int | None = None,
        fail_before_redact: bool = False,
        sampling_seed: int = 0,
    ) -> IngestBatchResult:
        """Ingest raw OTLP HTTP JSON or protobuf bytes with PII redaction and idempotent upserts."""
        limit_bytes = max_payload_bytes if max_payload_bytes is not None else self.max_payload_bytes
        if isinstance(raw_payload, bytes):
            if len(raw_payload) > limit_bytes:
                self._record_rejection(
                    "payload_too_large",
                    f"Payload size {len(raw_payload)} bytes exceeds limit {limit_bytes} bytes.",
                    status_code=413,
                )
            try:
                if "protobuf" in content_type.lower() or raw_payload[:1] == b"\n":
                    otlp_dict = decode_otlp_protobuf(raw_payload)
                else:
                    otlp_dict = json.loads(raw_payload.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
                self._record_rejection(
                    "malformed_payload",
                    f"Malformed OTLP payload bytes: {exc}",
                    status_code=400,
                )
        else:
            serialized = json.dumps(raw_payload, default=str).encode("utf-8")
            if len(serialized) > limit_bytes:
                self._record_rejection(
                    "payload_too_large",
                    f"Payload size {len(serialized)} bytes exceeds limit {limit_bytes} bytes.",
                    status_code=413,
                )
            otlp_dict = raw_payload

        if not isinstance(otlp_dict, dict) or not isinstance(otlp_dict.get("resourceSpans"), list):
            self._record_rejection(
                "malformed_payload",
                "Expected OTLP JSON object containing 'resourceSpans' list.",
                status_code=400,
            )

        for rs in otlp_dict.get("resourceSpans", []):
            for ss in rs.get("scopeSpans", []):
                sc_ver = ss.get("scope", {}).get("version")
                if sc_ver and str(sc_ver) not in SUPPORTED_SEMCONV_VERSIONS:
                    self._record_rejection(
                        "unsupported_semconv_version",
                        f"Unsupported OpenTelemetry scope/semconv version '{sc_ver}'.",
                        status_code=400,
                    )

        # Simulate crash boundary between receipt and redaction (T5-1.5-2: nothing written to disk)
        if fail_before_redact:
            raise RuntimeError("Simulated crash before PII redaction stage.")

        spans, redact_count, dropped_disallowed = self._flatten_otlp_spans(
            otlp_dict, tenant_id=tenant_id
        )
        rules_ver = getattr(self.redactor, "RULES_VERSION", "2026.12.1")
        if not spans:
            fidelity = IngestFidelityReport(
                source_system=preferred_profile or "unknown",
                profile_name=preferred_profile or "unknown",
                redaction_rules_version=rules_ver,
                redacted_attribute_count=redact_count,
                dropped_disallowed_attributes=dropped_disallowed,
            )
            return IngestBatchResult(fidelity=fidelity)

        prof, profile_matched = select_mapping_profile_with_match(
            spans, self.profiles, preferred_profile=preferred_profile
        )
        by_trace: dict[str, list[dict[str, Any]]] = {}
        for sp in spans:
            by_trace.setdefault(sp["traceId"], []).append(sp)

        # Split traces containing multiple explicit turn.index values into turn-linked bundles (R1.2)
        groups: list[tuple[str, str | None, list[dict[str, Any]]]] = []
        for source_tid, trace_spans in by_trace.items():
            by_turn: dict[int, list[dict[str, Any]]] = {}
            for sp in trace_spans:
                t_idx = int(sp.get("attributes", {}).get("turn.index", 0) or 0)
                by_turn.setdefault(t_idx, []).append(sp)
            if len(by_turn) <= 1:
                groups.append((source_tid, None, trace_spans))
            else:
                for t_idx in sorted(by_turn):
                    groups.append((source_tid, f"turn:{t_idx}", by_turn[t_idx]))

        result = IngestBatchResult()
        unmapped_counts: dict[str, int] = {}
        req_present_total = 0
        req_expected_total = 0
        used_keys_global: set[str] = set()
        matched_rules_global: set[str] = set()
        passing_full_kept = 0
        bytes_used = 0

        for source_tid, turn_suffix, trace_spans in groups:
            bundle, unmapped, req_p, req_e, has_fail = self._map_trace_group(
                source_tid,
                trace_spans,
                prof,
                tenant_id=tenant_id,
                source_file_digest=source_file_digest,
                used_keys_global=used_keys_global,
                turn_suffix=turn_suffix,
                profile_matched=profile_matched,
                matched_artifact_rules_global=matched_rules_global,
            )
            req_present_total += req_p
            req_expected_total += req_e
            for uk in unmapped:
                unmapped_counts[uk] = unmapped_counts.get(uk, 0) + 1
            if unmapped:
                result.redacted_unmapped[bundle.trace_id] = unmapped

            # Idempotent upsert check keyed by deterministic source trace_id
            existing = await self.trace_store.aget_trace(bundle.trace_id)
            if existing is not None:
                result.skipped_duplicates += 1
                continue

            payload_size = len(bundle.model_dump_json().encode("utf-8"))
            keep_full = has_fail or (
                passing_full_kept < self.sampling.max_passing_full_traces
                and (bytes_used + payload_size) <= self.sampling.max_total_bytes
            )
            if not has_fail and keep_full and self.sampling.passing_sample_rate < 1.0:
                bucket = int.from_bytes(
                    hashlib.sha256(f"{sampling_seed}:{bundle.trace_id}".encode()).digest()[:2],
                    "big",
                )
                keep_full = (bucket / 65535.0) <= self.sampling.passing_sample_rate

            if keep_full:
                if not has_fail:
                    passing_full_kept += 1
                bytes_used += payload_size
            else:
                result.sampled_metadata_only += 1
                bundle = bundle.model_copy(
                    update={
                        "task_input": "[SAMPLED_METADATA_ONLY]",
                        "output": "[SAMPLED_METADATA_ONLY]",
                        "trajectory": [],
                        "tool_calls": [],
                        "domain_artifacts": {},
                        "metadata": {**bundle.metadata, "sampled_metadata_only": True},
                    }
                )

            await self.trace_store.asave_trace(bundle, redact_pii=False)
            result.bundles.append(bundle)

        fidelity_score = (
            round(req_present_total / float(req_expected_total), 4)
            if req_expected_total > 0
            else 0.0
        )
        zero_match_rules = [
            rule.target_key
            for rule in prof.artifact_rules
            if rule.target_key not in matched_rules_global
        ]
        fidelity = IngestFidelityReport(
            source_system=prof.profile_name,
            profile_name=prof.profile_name,
            profile_version=prof.profile_version,
            semconv_version=prof.semconv_version,
            unprofiled=not profile_matched,
            redaction_rules_version=rules_ver,
            total_traces=len(groups),
            total_spans=len(spans),
            required_fields_present=req_present_total,
            required_fields_total=req_expected_total,
            fidelity_score=fidelity_score,
            unmapped_attribute_counts=unmapped_counts,
            zero_match_extraction_rules=zero_match_rules,
            redacted_attribute_count=redact_count,
            dropped_disallowed_attributes=dropped_disallowed,
        )
        result.fidelity = fidelity
        self._last_fidelity_by_source[f"{tenant_id}:{prof.profile_name}"] = fidelity
        await self.trace_store.alog_audit_event(
            "otlp_traces_ingested",
            {
                "tenant_id": tenant_id,
                "source_system": prof.profile_name,
                "ingested_count": len(result.bundles),
                "skipped_duplicates": result.skipped_duplicates,
                "sampled_metadata_only": result.sampled_metadata_only,
                "fidelity_score": fidelity_score,
                "source_file_digest": source_file_digest or "",
                "redaction_rules_version": rules_ver,
            },
        )
        return result

    def ingest_otlp(
        self,
        raw_payload: bytes | dict[str, Any],
        *,
        tenant_id: str,
        content_type: str = "application/json",
        preferred_profile: str | None = None,
        source_file_digest: str | None = None,
        max_payload_bytes: int | None = None,
        fail_before_redact: bool = False,
        sampling_seed: int = 0,
    ) -> IngestBatchResult:
        """Synchronous convenience wrapper around `ingest_otlp_payload`."""
        import asyncio

        coro = self.ingest_otlp_payload(
            raw_payload,
            tenant_id=tenant_id,
            content_type=content_type,
            preferred_profile=preferred_profile,
            source_file_digest=source_file_digest,
            max_payload_bytes=max_payload_bytes,
            fail_before_redact=fail_before_redact,
            sampling_seed=sampling_seed,
        )
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        raise RuntimeError("Use `await ingest_otlp_payload(...)` inside an active event loop.")

    async def ingest_trace_file(
        self,
        file_path: Path | str,
        *,
        tenant_id: str,
        preferred_profile: str | None = None,
        start_line: int = 0,
        delete_source_after_import: bool = False,
        imported_at_epoch: int | None = None,
    ) -> IngestBatchResult:
        """Import exported OTLP JSON, protobuf, or JSONL trace files (R1.10)."""
        path = Path(file_path)
        raw_bytes = path.read_bytes()
        file_digest = hashlib.sha256(raw_bytes).hexdigest()
        now_ts = int(imported_at_epoch or 0)

        try:
            if path.suffix.lower() in {".pb", ".bin"}:
                batch = await self.ingest_otlp_payload(
                    raw_bytes,
                    tenant_id=tenant_id,
                    content_type="application/x-protobuf",
                    preferred_profile=preferred_profile,
                    source_file_digest=file_digest,
                )
            elif path.suffix.lower() == ".jsonl":
                spans: list[dict[str, Any]] = []
                invalid_lines: list[int] = []
                all_lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
                last_idx = start_line
                for line_idx, line in enumerate(all_lines):
                    if line_idx < start_line:
                        continue
                    last_idx = line_idx + 1
                    clean = line.strip()
                    if not clean:
                        continue
                    try:
                        obj = json.loads(clean)
                    except json.JSONDecodeError:
                        invalid_lines.append(line_idx + 1)
                        continue
                    if not isinstance(obj, dict):
                        invalid_lines.append(line_idx + 1)
                        continue
                    if "resourceSpans" in obj:
                        batch = await self.ingest_otlp_payload(
                            obj,
                            tenant_id=tenant_id,
                            preferred_profile=preferred_profile,
                            source_file_digest=file_digest,
                        )
                        batch.invalid_line_numbers = invalid_lines
                        batch.last_processed_line = last_idx
                        break
                    attrs_row = dict(obj.get("attributes") or obj)
                    if "agent_id" in obj and "gen_ai.agent.name" not in attrs_row:
                        attrs_row["gen_ai.agent.name"] = obj["agent_id"]
                    if "input" in obj and "gen_ai.prompt" not in attrs_row:
                        attrs_row["gen_ai.prompt"] = obj["input"]
                    if "output" in obj and "gen_ai.completion" not in attrs_row:
                        attrs_row["gen_ai.completion"] = obj["output"]
                    spans.append(
                        {
                            "traceId": str(obj.get("trace_id") or obj.get("traceId") or uuid.uuid4().hex),
                            "spanId": str(obj.get("span_id") or obj.get("spanId") or uuid.uuid4().hex[:16]),
                            "name": str(obj.get("name", "agent_turn")),
                            "attributes": attrs_row,
                        }
                    )
                else:
                    if spans:
                        wrapped = {
                            "resourceSpans": [
                                {
                                    "scopeSpans": [
                                        {
                                            "scope": {"name": preferred_profile or "gen_ai"},
                                            "spans": spans,
                                        }
                                    ]
                                }
                            ]
                        }
                        batch = await self.ingest_otlp_payload(
                            wrapped,
                            tenant_id=tenant_id,
                            preferred_profile=preferred_profile,
                            source_file_digest=file_digest,
                        )
                    else:
                        batch = IngestBatchResult(
                            fidelity=IngestFidelityReport(
                                source_system=preferred_profile or "jsonl",
                                profile_name=preferred_profile or "jsonl",
                            )
                        )
                    batch.invalid_line_numbers = invalid_lines
                    batch.last_processed_line = last_idx
            else:
                parsed = json.loads(raw_bytes.decode("utf-8"))
                batch = await self.ingest_otlp_payload(
                    parsed,
                    tenant_id=tenant_id,
                    preferred_profile=preferred_profile,
                    source_file_digest=file_digest,
                )

            if batch.bundles:
                self._imported_retention_records.append(
                    {
                        "tenant_id": tenant_id,
                        "file_digest": file_digest,
                        "trace_ids": [b.trace_id for b in batch.bundles],
                        "imported_at_epoch": now_ts,
                    }
                )
            return batch
        finally:
            if delete_source_after_import and path.exists():
                path.unlink()

    async def purge_expired_imports(
        self,
        *,
        tenant_id: str,
        retention_days: int,
        now_epoch: int,
    ) -> dict[str, Any]:
        """Delete imported trace records & file metadata past retention expiry with audit event (R1.10)."""
        cutoff = now_epoch - retention_days * 86400
        kept: list[dict[str, Any]] = []
        purged_digests: list[str] = []
        purged_trace_ids: list[str] = []
        for rec in self._imported_retention_records:
            if rec["tenant_id"] == tenant_id and int(rec["imported_at_epoch"]) <= cutoff:
                purged_digests.append(rec["file_digest"])
                purged_trace_ids.extend(rec["trace_ids"])
                if hasattr(self.trace_store, "delete_traces"):
                    self.trace_store.delete_traces(rec["trace_ids"])
            else:
                kept.append(rec)
        self._imported_retention_records = kept
        if purged_digests:
            await self.trace_store.alog_audit_event(
                "imported_traces_retention_purged",
                {
                    "tenant_id": tenant_id,
                    "purged_file_digests": purged_digests,
                    "purged_trace_count": len(purged_trace_ids),
                    "retention_days": retention_days,
                },
            )
        return {
            "purged_file_digests": purged_digests,
            "purged_trace_count": len(purged_trace_ids),
        }

    def get_fidelity_reports(self, *, tenant_id: str | None = None) -> list[IngestFidelityReport]:
        out: list[IngestFidelityReport] = []
        for key, rep in sorted(self._last_fidelity_by_source.items()):
            if tenant_id is None or key.startswith(f"{tenant_id}:"):
                out.append(rep)
        return out


# ---------------------------------------------------------------------------
# R1.8 & R1.9 Helpers: Trace -> Benchmark Candidate & Capability Ladder L0–L4
# ---------------------------------------------------------------------------


def trace_to_benchmark_candidate(
    bundle: ExecutionBundle,
    *,
    expected_output: str | None = None,
    environment_hints: dict[str, Any] | None = None,
    failure_tags: list[str] | None = None,
    trigger_reason: str = "ingested_trace_promotion",
) -> RegressionCandidate:
    """Convert an ingested real/synthetic trace into a reviewed dataset candidate (R1.8)."""
    meta_hints = dict(environment_hints or {})
    if bundle.domain_artifacts:
        meta_hints.setdefault("artifact_keys", sorted(bundle.domain_artifacts.keys()))
    artifacts = {
        **bundle.domain_artifacts,
        **({"expected_hint": expected_output} if expected_output else {}),
        **({"environment_hints": meta_hints} if meta_hints else {}),
    }
    return RegressionCandidate(
        trace_id=bundle.trace_id,
        agent_id=bundle.agent_id,
        agent_version=bundle.agent_version,
        task_input=bundle.task_input,
        user_context=bundle.user_context,
        trajectory=list(bundle.trajectory),
        output=bundle.output,
        final_env_state=dict(bundle.final_env_state),
        domain_artifacts=artifacts,
        failure_tags=list(failure_tags or [f"source:{bundle.source_system or 'native'}"]),
        trigger_reason=trigger_reason,
    )


def assess_agent_capability(
    agent_id: str,
    *,
    has_traces: bool = False,
    has_verifier_specs: bool = False,
    has_bundle_repo: bool = False,
    has_environment_adapter: bool = False,
    has_datasets: bool = False,
    has_routing_integration: bool = False,
) -> AgentCapabilityReport:
    """Compute customer adoption level (L0..L4) and gate unsupported features (R1.9)."""
    enabled: list[str] = []
    disabled: dict[str, str] = {}
    level: CapabilityLevel = "L0"

    if has_traces:
        enabled.extend(["ingest", "redaction", "storage"])
    else:
        disabled["evaluate"] = "No traces ingested yet."

    if has_traces and has_verifier_specs:
        level = "L1"
        enabled.extend(["async_grading", "calibration", "regression_queue", "fault_attribution"])
    elif has_traces:
        disabled["L1_evaluate"] = "Verifier specs required to evaluate ingested traces."

    if level == "L1" and has_bundle_repo:
        level = "L2"
        enabled.append("fixer_pull_requests_unverified")
    else:
        disabled["L2_propose"] = "Bundle repository required to propose candidate patches."

    if level == "L2" and has_environment_adapter and has_datasets:
        level = "L3"
        enabled.extend(["offline_benchmark", "statistical_gate", "version_promotion", "evidence_packs"])
    else:
        disabled["L3_verify"] = "EnvironmentAdapter and datasets required for offline promotion gate."

    if level == "L3" and has_routing_integration:
        level = "L4"
        enabled.extend(["progressive_canary", "auto_rollback"])
    else:
        disabled["L4_deploy"] = "Routing integration required for canary & rollback delivery."

    return AgentCapabilityReport(
        agent_id=agent_id,
        capability_level=level,
        has_traces=has_traces,
        has_verifier_specs=has_verifier_specs,
        has_bundle_repo=has_bundle_repo,
        has_environment_adapter=has_environment_adapter,
        has_datasets=has_datasets,
        has_routing_integration=has_routing_integration,
        enabled_features=enabled,
        disabled_features=disabled,
    )


def map_public_otel_trace_record(raw_record: dict[str, Any]) -> dict[str, Any]:
    """Normalize public GenAI OTel dataset records (e.g. Exgentic/agent-llm-traces) to OTLP JSON.

    Keeps zero PII in defaults and routes through the same `TraceIngestor.ingest_otlp_payload`
    pipeline cleanly.
    """
    if "resourceSpans" in raw_record:
        return raw_record
    spans = raw_record.get("spans") or []
    trace_id = str(raw_record.get("trace_id") or uuid.uuid4().hex)
    mapped_spans = []
    for idx, sp in enumerate(spans):
        attrs = dict(sp.get("attributes") or {})
        attrs.setdefault("gen_ai.agent.name", str(raw_record.get("agent_id", "public_agent")))
        mapped_spans.append(
            {
                "traceId": trace_id,
                "spanId": str(sp.get("span_id") or f"{idx + 1:016x}"),
                "name": str(sp.get("name", "span")),
                "startTimeUnixNano": int(sp.get("start_ns", (idx + 1) * 1_000_000)),
                "endTimeUnixNano": int(sp.get("end_ns", (idx + 2) * 1_000_000)),
                "status": sp.get("status", {}),
                "attributes": attrs,
            }
        )
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": {"service.name": str(raw_record.get("agent_id", "public_agent"))}},
                "scopeSpans": [{"scope": {"name": str(raw_record.get("framework", "gen_ai"))}, "spans": mapped_spans}],
            }
        ]
    }


__all__ = [
    "DEFAULT_PROFILES_DIR",
    "PINNED_GENAI_ATTRIBUTE_KEYS",
    "PINNED_OPENINFERENCE_ATTRIBUTE_KEYS",
    "SUPPORTED_SEMCONV_VERSIONS",
    "ArtifactLiftRule",
    "IngestBatchResult",
    "MappingProfile",
    "PullConnector",
    "PullConnectorConfig",
    "SamplingBudgetConfig",
    "TraceIngestValidationError",
    "TraceIngestor",
    "assess_agent_capability",
    "decode_otlp_protobuf",
    "encode_otlp_protobuf_minimal",
    "load_mapping_profiles",
    "map_public_otel_trace_record",
    "select_mapping_profile",
    "select_mapping_profile_with_match",
    "trace_to_benchmark_candidate",
    "utc_now_iso",
]
