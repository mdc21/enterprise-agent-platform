"""Verified JWT/OIDC Authentication & Version ID Validation (Phase 3.5 Wave 1).

Identity (`user_id`, `roles`) is extracted strictly from cryptographically verified
bearer tokens—never from request bodies or bare HTTP headers.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from typing import Any

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from pydantic import BaseModel, Field

from eval_framework.schemas import UserContext

VERSION_ID_RE = re.compile(r"^v\d+$")


class AuthError(Exception):
    """Authentication (401) or Authorization (403) failure."""

    def __init__(self, message: str, *, status_code: int = 401) -> None:
        super().__init__(message)
        self.status_code = status_code


class VerifiedPrincipal(BaseModel):
    """Cryptographically verified caller identity extracted from JWT/OIDC claims."""

    user_id: str
    roles: list[str] = Field(default_factory=list)
    tenant_id: str = "default"
    issuer: str | None = None
    claims: dict[str, Any] = Field(default_factory=dict)

    def to_user_context(self) -> UserContext:
        return UserContext(
            user_id=self.user_id,
            roles=list(self.roles),
            attributes={
                "tenant_id": self.tenant_id,
                **({"issuer": self.issuer} if self.issuer else {}),
            },
        )


def validate_version_id(version: str) -> str:
    """Strictly validate version identifier against ^v\\d+$ (prevents path traversal)."""
    cleaned = version.strip()
    if not VERSION_ID_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid version identifier '{version}'. Must strictly match '^v\\d+$' (e.g., 'v1')."
        )
    return cleaned


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    pad = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + pad)


def issue_hs256_token(
    *,
    sub: str,
    roles: list[str],
    secret: str,
    ttl_seconds: int = 3600,
    iss: str | None = None,
    aud: str | None = None,
    extra_claims: dict[str, Any] | None = None,
) -> str:
    """Mint an HS256-signed JWT for testing and local development."""
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload: dict[str, Any] = {
        "sub": sub,
        "roles": list(roles),
        "iat": now,
        "exp": now + ttl_seconds,
    }
    if iss:
        payload["iss"] = iss
    if aud:
        payload["aud"] = aud
    if extra_claims:
        payload.update(extra_claims)

    h_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}"


def _rsa_public_key_from_jwk(jwk: dict[str, Any]) -> rsa.RSAPublicKey:
    n = int.from_bytes(_b64url_decode(jwk["n"]), "big")
    e = int.from_bytes(_b64url_decode(jwk["e"]), "big")
    return rsa.RSAPublicNumbers(e, n).public_key()


class TokenVerifier:
    """Verifies HS256 or RS256 (OIDC/JWKS) JWT bearer tokens and extracts verified roles."""

    def __init__(
        self,
        *,
        hs256_secret: str | None = None,
        rs256_public_key_pem: str | None = None,
        jwks_url: str | None = None,
        jwks_keys: list[dict[str, Any]] | None = None,
        issuer: str | None = None,
        audience: str | None = None,
        clock_skew_seconds: int = 30,
    ) -> None:
        self.hs256_secret = hs256_secret or os.getenv("EVAL_JWT_SECRET")
        self.rs256_public_key_pem = rs256_public_key_pem or os.getenv("EVAL_OIDC_PUBLIC_KEY_PEM")
        self.jwks_url = jwks_url or os.getenv("EVAL_OIDC_JWKS_URL")
        self._jwks_cache: list[dict[str, Any]] = list(jwks_keys or [])
        self.issuer = issuer or os.getenv("EVAL_OIDC_ISSUER")
        self.audience = audience or os.getenv("EVAL_OIDC_AUDIENCE")
        self.clock_skew_seconds = clock_skew_seconds

    def _get_jwks(self) -> list[dict[str, Any]]:
        if self._jwks_cache:
            return self._jwks_cache
        if not self.jwks_url:
            return []
        resp = httpx.get(self.jwks_url, timeout=5.0)
        resp.raise_for_status()
        self._jwks_cache = list(resp.json().get("keys", []))
        return self._jwks_cache

    def _verify_rs256(self, signing_input: bytes, signature: bytes, kid: str | None) -> None:
        keys: list[rsa.RSAPublicKey] = []
        if self.rs256_public_key_pem:
            loaded = serialization.load_pem_public_key(self.rs256_public_key_pem.encode("utf-8"))
            if isinstance(loaded, rsa.RSAPublicKey):
                keys.append(loaded)
        for jwk in self._get_jwks():
            if jwk.get("kty") != "RSA":
                continue
            if kid and jwk.get("kid") and jwk.get("kid") != kid:
                continue
            keys.append(_rsa_public_key_from_jwk(jwk))

        if not keys:
            raise AuthError("RS256 token rejected: no matching OIDC/RSA public key configured.", status_code=401)

        for key in keys:
            try:
                key.verify(signature, signing_input, padding.PKCS1v15(), hashes.SHA256())
                return
            except InvalidSignature:
                continue
        raise AuthError("Invalid RS256 token signature.", status_code=401)

    def verify_bearer_header(self, authorization_header: str | None) -> VerifiedPrincipal:
        if not authorization_header or not authorization_header.strip():
            raise AuthError("Missing Authorization bearer token.", status_code=401)
        parts = authorization_header.strip().split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
            raise AuthError("Invalid Authorization header; expected 'Bearer <token>'.", status_code=401)
        return self.verify_token(parts[1].strip())

    def verify_token(self, token: str) -> VerifiedPrincipal:
        segments = token.split(".")
        if len(segments) != 3:
            raise AuthError("Malformed JWT token.", status_code=401)

        h_b64, p_b64, s_b64 = segments
        try:
            header = json.loads(_b64url_decode(h_b64))
            payload = json.loads(_b64url_decode(p_b64))
            signature = _b64url_decode(s_b64)
        except Exception as exc:
            raise AuthError(f"Failed to decode JWT segments: {exc}", status_code=401) from exc

        alg = str(header.get("alg", "")).upper()
        signing_input = f"{h_b64}.{p_b64}".encode("ascii")

        if alg == "HS256":
            if not self.hs256_secret:
                raise AuthError("HS256 verification unavailable: EVAL_JWT_SECRET not configured.", status_code=401)
            expected = hmac.new(
                self.hs256_secret.encode("utf-8"), signing_input, hashlib.sha256
            ).digest()
            if not hmac.compare_digest(signature, expected):
                raise AuthError("Invalid HS256 token signature.", status_code=401)
        elif alg == "RS256":
            self._verify_rs256(signing_input, signature, header.get("kid"))
        else:
            raise AuthError(f"Unsupported or disallowed JWT algorithm '{alg}'.", status_code=401)

        now = int(time.time())
        exp = payload.get("exp")
        if exp is None:
            raise AuthError("JWT missing required 'exp' claim.", status_code=401)
        if int(exp) + self.clock_skew_seconds < now:
            raise AuthError("JWT token has expired.", status_code=401)

        nbf = payload.get("nbf")
        if nbf is not None and int(nbf) - self.clock_skew_seconds > now:
            raise AuthError("JWT token is not yet valid ('nbf').", status_code=401)

        if self.issuer and payload.get("iss") != self.issuer:
            raise AuthError("JWT issuer mismatch.", status_code=401)

        if self.audience:
            aud = payload.get("aud")
            aud_list = aud if isinstance(aud, list) else ([aud] if aud else [])
            if self.audience not in aud_list:
                raise AuthError("JWT audience mismatch.", status_code=401)

        sub = str(payload.get("sub") or "").strip()
        if not sub:
            raise AuthError("JWT missing required 'sub' (user_id) claim.", status_code=401)

        # Extract roles strictly from verified claims (supports standard `roles` or OIDC `realm_access.roles`)
        raw_roles = payload.get("roles")
        if raw_roles is None and isinstance(payload.get("realm_access"), dict):
            raw_roles = payload["realm_access"].get("roles")
        if isinstance(raw_roles, str):
            roles = [r.strip() for r in raw_roles.split(",") if r.strip()]
        elif isinstance(raw_roles, list):
            roles = [str(r).strip() for r in raw_roles if str(r).strip()]
        else:
            roles = []

        raw_tenant = payload.get("tenant_id") or payload.get("tid") or "default"
        tenant_id = str(raw_tenant).strip() or "default"

        return VerifiedPrincipal(
            user_id=sub,
            roles=roles,
            tenant_id=tenant_id,
            issuer=payload.get("iss"),
            claims=payload,
        )


def _hash_api_key(plaintext_key: str) -> str:
    return hashlib.sha256(plaintext_key.encode("utf-8")).hexdigest()


class TenantAPIKeyRecord(BaseModel):
    """Stored metadata for a hashed tenant-scoped API key (never stores plaintext secret)."""

    key_id: str
    tenant_id: str
    key_hash: str
    scopes: list[str] = Field(default_factory=lambda: ["ingest:otlp"])
    created_by: str = "system"
    revoked: bool = False
    expires_at_epoch: int | None = None


class TenantAPIKeyManager:
    """In-memory / serializable manager for tenant-scoped hashed API keys (R1.1, R7.2)."""

    def __init__(self) -> None:
        self._records_by_hash: dict[str, TenantAPIKeyRecord] = {}
        self._records_by_id: dict[str, TenantAPIKeyRecord] = {}

    def issue_key(
        self,
        *,
        tenant_id: str,
        scopes: list[str] | None = None,
        created_by: str = "admin",
        ttl_seconds: int | None = None,
    ) -> tuple[str, TenantAPIKeyRecord]:
        clean_tenant = tenant_id.strip()
        if not clean_tenant:
            raise ValueError("tenant_id is required when issuing an API key.")
        key_id = f"ak_{secrets.token_hex(6)}"
        plaintext = f"eap_{clean_tenant}_{secrets.token_urlsafe(24)}"
        expires = (int(time.time()) + ttl_seconds) if ttl_seconds is not None else None
        rec = TenantAPIKeyRecord(
            key_id=key_id,
            tenant_id=clean_tenant,
            key_hash=_hash_api_key(plaintext),
            scopes=list(scopes or ["ingest:otlp"]),
            created_by=created_by,
            expires_at_epoch=expires,
        )
        self._records_by_hash[rec.key_hash] = rec
        self._records_by_id[key_id] = rec
        return plaintext, rec

    def register_hashed_key(
        self,
        *,
        key_id: str,
        tenant_id: str,
        plaintext_or_hash: str,
        already_hashed: bool = False,
        scopes: list[str] | None = None,
        created_by: str = "system",
    ) -> TenantAPIKeyRecord:
        khash = plaintext_or_hash if already_hashed else _hash_api_key(plaintext_or_hash)
        rec = TenantAPIKeyRecord(
            key_id=key_id,
            tenant_id=tenant_id.strip() or "default",
            key_hash=khash,
            scopes=list(scopes or ["ingest:otlp"]),
            created_by=created_by,
        )
        self._records_by_hash[khash] = rec
        self._records_by_id[key_id] = rec
        return rec

    def revoke_key(self, key_id: str) -> bool:
        rec = self._records_by_id.get(key_id)
        if rec is None:
            return False
        updated = rec.model_copy(update={"revoked": True})
        self._records_by_id[key_id] = updated
        self._records_by_hash[updated.key_hash] = updated
        return True

    def verify_api_key(
        self,
        plaintext_key: str | None,
        *,
        required_scope: str | None = None,
        expected_tenant_id: str | None = None,
    ) -> VerifiedPrincipal:
        if not plaintext_key or not plaintext_key.strip():
            raise AuthError("Missing tenant API key.", status_code=401)
        candidate_hash = _hash_api_key(plaintext_key.strip())
        matched: TenantAPIKeyRecord | None = None
        for stored_hash, rec in self._records_by_hash.items():
            if hmac.compare_digest(candidate_hash, stored_hash):
                matched = rec
                break
        if matched is None:
            raise AuthError("Invalid API key.", status_code=401)
        if matched.revoked:
            raise AuthError("API key has been revoked.", status_code=401)
        if matched.expires_at_epoch is not None and int(time.time()) > matched.expires_at_epoch:
            raise AuthError("API key has expired.", status_code=401)
        if expected_tenant_id and matched.tenant_id != expected_tenant_id:
            raise AuthError(
                f"API key tenant mismatch: key belongs to '{matched.tenant_id}', "
                f"not '{expected_tenant_id}'.",
                status_code=403,
            )
        if required_scope and required_scope not in matched.scopes:
            raise AuthError(
                f"API key '{matched.key_id}' lacks required scope '{required_scope}'.",
                status_code=403,
            )
        return VerifiedPrincipal(
            user_id=f"apikey:{matched.key_id}",
            roles=["ingestor"],
            tenant_id=matched.tenant_id,
            issuer="tenant-api-key",
            claims={"key_id": matched.key_id, "scopes": matched.scopes},
        )


def require_any_role(principal: VerifiedPrincipal, allowed_roles: set[str]) -> None:
    """Enforce that verified principal holds at least one required role (raises 403 otherwise)."""
    caller = {r.lower() for r in principal.roles}
    allowed = {r.lower() for r in allowed_roles}
    if not (caller & allowed):
        raise AuthError(
            f"Forbidden: principal '{principal.user_id}' with roles {sorted(caller)} "
            f"requires one of {sorted(allowed)}.",
            status_code=403,
        )
