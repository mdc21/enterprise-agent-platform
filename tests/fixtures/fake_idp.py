"""FakeIdP fixture issuing configurable HS256 / none / expired / wrong-aud JWTs."""

from __future__ import annotations

import base64
import json
import time
from typing import Any

from eval_framework.auth import TokenVerifier, issue_hs256_token


class FakeIdP:
    """Test Identity Provider issuing signed and adversarial JWTs for acceptance tests."""

    def __init__(
        self,
        *,
        secret: str = "acceptance-fake-idp-secret-key-2026",
        issuer: str = "https://idp.acceptance.local",
        audience: str = "eval-platform-api",
    ) -> None:
        self.secret = secret
        self.issuer = issuer
        self.audience = audience

    def make_verifier(self) -> TokenVerifier:
        return TokenVerifier(
            hs256_secret=self.secret,
            issuer=self.issuer,
            audience=self.audience,
        )

    def issue(
        self,
        sub: str,
        roles: list[str],
        *,
        ttl_seconds: int = 3600,
        issuer: str | None = None,
        audience: str | None = None,
        secret: str | None = None,
        extra_claims: dict[str, Any] | None = None,
    ) -> str:
        return issue_hs256_token(
            sub=sub,
            roles=roles,
            secret=secret or self.secret,
            ttl_seconds=ttl_seconds,
            iss=issuer if issuer is not None else self.issuer,
            aud=audience if audience is not None else self.audience,
            extra_claims=extra_claims,
        )

    def header(self, sub: str, roles: list[str], **kwargs: Any) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.issue(sub, roles, **kwargs)}"}

    def issue_alg_none(self, sub: str, roles: list[str]) -> str:
        now = int(time.time())
        hdr = base64.urlsafe_b64encode(json.dumps({"alg": "none", "typ": "JWT"}).encode()).rstrip(b"=")
        pay = base64.urlsafe_b64encode(
            json.dumps(
                {
                    "sub": sub,
                    "roles": roles,
                    "iss": self.issuer,
                    "aud": self.audience,
                    "iat": now,
                    "exp": now + 3600,
                }
            ).encode()
        ).rstrip(b"=")
        return f"{hdr.decode()}.{pay.decode()}."
