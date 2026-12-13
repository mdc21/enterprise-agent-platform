"""Deterministic LLM Response Cassettes for Offline CI T1 Gates (Phase 4 Wave A — Item A3).

Cassettes are keyed by SHA-256 of `(model_spec, system_prompt, user_prompt, json_mode)` so
PR CI checks (`T1`) can replay exact recorded LLM responses with zero live API cost or drift.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from eval_framework.llm_gateway import LLMCallResponse


class CassetteMissError(KeyError):
    """Raised in strict 'replay' mode when no recorded cassette matches the request hash."""


def compute_cassette_key(
    *,
    model_spec: str,
    system_prompt: str,
    user_prompt: str,
    json_mode: bool,
) -> str:
    canonical = json.dumps(
        {
            "model_spec": model_spec,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "json_mode": bool(json_mode),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


class CassetteStore:
    """JSON-backed deterministic LLM cassette store (`replay` | `record` | `auto`)."""

    def __init__(
        self,
        cassette_dir: Path | str,
        *,
        mode: Literal["replay", "record", "auto"] = "replay",
    ) -> None:
        self.cassette_dir = Path(cassette_dir)
        self.mode = mode
        if mode in {"record", "auto"}:
            self.cassette_dir.mkdir(parents=True, exist_ok=True)

    def _entry_path(self, key: str) -> Path:
        return self.cassette_dir / f"{key}.json"

    def get(
        self,
        *,
        model_spec: str,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool,
    ) -> LLMCallResponse | None:
        key = compute_cassette_key(
            model_spec=model_spec,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_mode=json_mode,
        )
        path = self._entry_path(key)
        if not path.exists():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        resp = LLMCallResponse.model_validate(raw["response"])
        resp.raw_metadata["cassette_hit"] = True
        resp.raw_metadata["cassette_key"] = key
        return resp

    def save(
        self,
        *,
        model_spec: str,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool,
        response: LLMCallResponse,
    ) -> str:
        self.cassette_dir.mkdir(parents=True, exist_ok=True)
        key = compute_cassette_key(
            model_spec=model_spec,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_mode=json_mode,
        )
        payload = {
            "key": key,
            "model_spec": model_spec,
            "json_mode": bool(json_mode),
            "response": response.model_dump(mode="json"),
        }
        self._entry_path(key).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return key
