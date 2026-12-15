"""Signed Audit Evidence Packs, KMS Signers, NIST RMF Mapping & Replay Kit (Phase 5 WS6).

Implements Requirements R6.1–R6.7:
- R6.1: Content-addressed pack containing artifact digests, gate report, calibration status,
        approvals, attribution summary, deployment/rollback records, redaction stats, & audit chain result.
- R6.2: Customer KMS `KeySigner` interface (`LocalEd25519KeySigner` default + AWS KMS / GCP KMS /
        HashiCorp Vault Transit configuration-driven adapters) + offline `verify_evidence_pack`.
- R6.3/R6.4: Versioned JSON + HTML export + customizable NIST AI RMF control mapping template.
- R6.5/R6.6/R6.7: Zero raw payloads by default (`raw` requires approval_id), optional replay kit, legal-hold flag.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from pydantic import BaseModel, Field

from eval_framework.schemas import utc_now_iso

DEFAULT_NIST_AI_RMF_MAPPINGS: list[dict[str, str]] = [
    {
        "control_id": "GOVERN-1.2",
        "title": "Trustworthy AI Governance & Accountability",
        "pack_section": "approvals_and_actor_chain",
    },
    {
        "control_id": "MAP-2.3",
        "title": "AI Risk & Attribution Taxonomy Tracking",
        "pack_section": "attribution_summary",
    },
    {
        "control_id": "MEASURE-2.5",
        "title": "Pre-Release Statistical Gate & Calibration Verification",
        "pack_section": "gate_and_calibration",
    },
    {
        "control_id": "MANAGE-4.1",
        "title": "Post-Deployment Monitoring, Canary Rollback & Audit Trail",
        "pack_section": "deployment_and_audit_chain",
    },
]


# ---------------------------------------------------------------------------
# R6.2: Customer-Managed Key Signer Protocol & Adapters
# ---------------------------------------------------------------------------


class SignatureEnvelope(BaseModel):
    algorithm: str
    key_ref: str
    signature_b64: str
    public_key_pem: str | None = None
    signed_at: str = Field(default_factory=utc_now_iso)


class KeySigner(ABC):
    """Customer KMS signing interface storing key references cleanly without leaking keys."""

    key_ref: str
    algorithm: str

    @abstractmethod
    def sign(self, digest_hex: str) -> SignatureEnvelope:
        ...

    @abstractmethod
    def verify(self, digest_hex: str, envelope: SignatureEnvelope) -> bool:
        ...


class LocalEd25519KeySigner(KeySigner):
    """Default zero-infra Ed25519 local key signer with full offline verification (R6.2)."""

    def __init__(
        self,
        *,
        private_key: Ed25519PrivateKey | None = None,
        key_ref: str = "local:ed25519:dev-default",
    ) -> None:
        self._priv = private_key or Ed25519PrivateKey.generate()
        self._pub = self._priv.public_key()
        self.key_ref = key_ref
        self.algorithm = "Ed25519"

    def public_key_pem(self) -> str:
        return self._pub.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        ).decode("utf-8")

    def sign(self, digest_hex: str) -> SignatureEnvelope:
        sig = self._priv.sign(digest_hex.encode("utf-8"))
        return SignatureEnvelope(
            algorithm=self.algorithm,
            key_ref=self.key_ref,
            signature_b64=base64.b64encode(sig).decode("ascii"),
            public_key_pem=self.public_key_pem(),
        )

    def verify(self, digest_hex: str, envelope: SignatureEnvelope) -> bool:
        return verify_ed25519_signature(digest_hex, envelope)


class ConfiguredKMSKeySigner(KeySigner):
    """Config-driven external KMS adapter supporting `aws_kms`, `gcp_kms`, and `vault_transit`."""

    def __init__(
        self,
        *,
        provider: str,
        key_ref: str,
        sign_fn: Callable[[bytes], bytes],
        verify_fn: Callable[[bytes, bytes], bool],
    ) -> None:
        if provider not in {"aws_kms", "gcp_kms", "vault_transit"}:
            raise ValueError(f"Unsupported KMS provider '{provider}'.")
        self.provider = provider
        self.key_ref = key_ref
        self.algorithm = f"{provider}:SHA256"
        self._sign_fn = sign_fn
        self._verify_fn = verify_fn

    def sign(self, digest_hex: str) -> SignatureEnvelope:
        sig_bytes = self._sign_fn(digest_hex.encode("utf-8"))
        return SignatureEnvelope(
            algorithm=self.algorithm,
            key_ref=self.key_ref,
            signature_b64=base64.b64encode(sig_bytes).decode("ascii"),
        )

    def verify(self, digest_hex: str, envelope: SignatureEnvelope) -> bool:
        try:
            raw_sig = base64.b64decode(envelope.signature_b64.encode("ascii"))
            return bool(self._verify_fn(digest_hex.encode("utf-8"), raw_sig))
        except Exception:  # noqa: BLE001
            return False


def verify_ed25519_signature(digest_hex: str, envelope: SignatureEnvelope) -> bool:
    if not envelope.public_key_pem:
        return False
    try:
        loaded = serialization.load_pem_public_key(envelope.public_key_pem.encode("utf-8"))
        if not isinstance(loaded, Ed25519PublicKey):
            return False
        sig = base64.b64decode(envelope.signature_b64.encode("ascii"))
        loaded.verify(sig, digest_hex.encode("utf-8"))
        return True
    except (InvalidSignature, ValueError):
        return False


# ---------------------------------------------------------------------------
# Audit Evidence Pack Schema, Generator & Offline Verifier
# ---------------------------------------------------------------------------


class AuditEvidencePack(BaseModel):
    pack_schema_version: str = "1.0"
    pack_id: str = ""
    tenant_id: str = "default"
    agent_id: str
    agent_version: str
    artifact_digests: dict[str, str] = Field(default_factory=dict)
    gate_report: dict[str, Any] = Field(default_factory=dict)
    calibration_status: dict[str, Any] = Field(default_factory=dict)
    approvals: list[dict[str, Any]] = Field(default_factory=list)
    attribution_summary: dict[str, Any] = Field(default_factory=dict)
    deployment_timeline: list[dict[str, Any]] = Field(default_factory=list)
    incident_rollback_records: list[dict[str, Any]] = Field(default_factory=list)
    redaction_summary: dict[str, Any] = Field(default_factory=dict)
    audit_chain_verification: dict[str, Any] = Field(default_factory=dict)
    control_mappings: list[dict[str, str]] = Field(default_factory=list)
    raw_payloads_included: bool = False
    raw_export_approval_id: str | None = None
    raw_payloads: list[dict[str, Any]] = Field(default_factory=list)
    replay_kit: dict[str, Any] | None = None
    legal_hold: bool = False
    generated_at: str = Field(default_factory=utc_now_iso)
    content_digest: str = ""
    signature: SignatureEnvelope | None = None

    def canonical_payload_for_digest(self) -> str:
        raw = self.model_dump(mode="json", exclude={"pack_id", "content_digest", "signature"})
        return json.dumps(raw, sort_keys=True, separators=(",", ":"), default=str)


def build_evidence_pack(
    *,
    tenant_id: str = "default",
    agent_id: str,
    agent_version: str,
    artifact_digests: dict[str, str],
    gate_report: dict[str, Any],
    calibration_status: dict[str, Any],
    approvals: list[dict[str, Any]],
    attribution_summary: dict[str, Any],
    deployment_timeline: list[dict[str, Any]],
    incident_rollback_records: list[dict[str, Any]],
    redaction_summary: dict[str, Any],
    audit_chain_verification: dict[str, Any],
    signer: KeySigner | None = None,
    custom_control_mappings: list[dict[str, str]] | None = None,
    include_raw_payloads: bool = False,
    raw_export_approval_id: str | None = None,
    raw_payloads: list[dict[str, Any]] | None = None,
    replay_kit: dict[str, Any] | None = None,
    legal_hold: bool = False,
) -> AuditEvidencePack:
    """Assemble and cryptographically sign a content-addressed Audit Evidence Pack (R6.1–R6.7)."""
    if include_raw_payloads and not raw_export_approval_id:
        raise PermissionError(
            "Exporting raw payloads inside an Audit Evidence Pack requires an explicit approval_id (R6.5)."
        )

    base = AuditEvidencePack(
        tenant_id=tenant_id,
        agent_id=agent_id,
        agent_version=agent_version,
        artifact_digests=dict(artifact_digests),
        gate_report=dict(gate_report),
        calibration_status=dict(calibration_status),
        approvals=list(approvals),
        attribution_summary=dict(attribution_summary),
        deployment_timeline=list(deployment_timeline),
        incident_rollback_records=list(incident_rollback_records),
        redaction_summary=dict(redaction_summary),
        audit_chain_verification=dict(audit_chain_verification),
        control_mappings=list(custom_control_mappings or DEFAULT_NIST_AI_RMF_MAPPINGS),
        raw_payloads_included=include_raw_payloads,
        raw_export_approval_id=raw_export_approval_id if include_raw_payloads else None,
        raw_payloads=list(raw_payloads or []) if include_raw_payloads else [],
        replay_kit=replay_kit,
        legal_hold=legal_hold,
    )
    digest = hashlib.sha256(base.canonical_payload_for_digest().encode("utf-8")).hexdigest()
    pack_id = f"pack-{digest[:16]}"
    active_signer = signer or LocalEd25519KeySigner()
    envelope = active_signer.sign(digest)
    return base.model_copy(
        update={"pack_id": pack_id, "content_digest": digest, "signature": envelope}
    )


def verify_evidence_pack(
    pack: AuditEvidencePack | dict[str, Any] | str,
    *,
    signer: KeySigner | None = None,
) -> tuple[bool, list[str]]:
    """Verify content-addressed digest & cryptographic signature offline (R6.2)."""
    errors: list[str] = []
    if isinstance(pack, str):
        parsed = AuditEvidencePack.model_validate_json(pack)
    elif isinstance(pack, dict):
        parsed = AuditEvidencePack.model_validate(pack)
    else:
        parsed = pack

    recomputed = hashlib.sha256(parsed.canonical_payload_for_digest().encode("utf-8")).hexdigest()
    if recomputed != parsed.content_digest:
        errors.append("Content digest mismatch: pack body was altered.")
    if parsed.pack_id != f"pack-{recomputed[:16]}":
        errors.append("Content-addressed pack_id mismatch.")
    if parsed.signature is None:
        errors.append("Missing cryptographic signature.")
    else:
        sig_ok = (
            signer.verify(parsed.content_digest, parsed.signature)
            if signer is not None
            else verify_ed25519_signature(parsed.content_digest, parsed.signature)
        )
        if not sig_ok:
            errors.append("Signature verification failed.")
    return len(errors) == 0, errors


def render_evidence_pack_html(pack: AuditEvidencePack) -> str:
    """Render human-readable self-contained HTML compliance view (R6.3)."""
    controls_rows = "".join(
        f"<tr><td>{html.escape(c.get('control_id', ''))}</td>"
        f"<td>{html.escape(c.get('title', ''))}</td>"
        f"<td>{html.escape(c.get('pack_section', ''))}</td></tr>"
        for c in pack.control_mappings
    )
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>Audit Evidence Pack {html.escape(pack.pack_id)}</title></head><body>"
        f"<h1>Audit Evidence Pack: {html.escape(pack.pack_id)}</h1>"
        f"<p>Agent: {html.escape(pack.agent_id)} ({html.escape(pack.agent_version)}) | "
        f"Digest: <code>{html.escape(pack.content_digest)}</code> | "
        f"Raw Payloads: {pack.raw_payloads_included} | Legal Hold: {pack.legal_hold}</p>"
        "<h2>Control Mapping (Default NIST AI RMF)</h2>"
        "<table border='1'><thead><tr><th>Control</th><th>Title</th><th>Section</th></tr></thead>"
        f"<tbody>{controls_rows}</tbody></table>"
        "<h2>Audit Chain Verification</h2>"
        f"<pre>{html.escape(json.dumps(pack.audit_chain_verification, indent=2))}</pre>"
        "</body></html>"
    )


__all__ = [
    "DEFAULT_NIST_AI_RMF_MAPPINGS",
    "AuditEvidencePack",
    "ConfiguredKMSKeySigner",
    "KeySigner",
    "LocalEd25519KeySigner",
    "SignatureEnvelope",
    "build_evidence_pack",
    "render_evidence_pack_html",
    "verify_ed25519_signature",
    "verify_evidence_pack",
]
