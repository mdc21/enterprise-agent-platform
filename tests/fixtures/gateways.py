"""Deterministic LLM gateway fixtures: ScriptedGateway, FaultInjectingGateway, CassetteGateway."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import httpx

from eval_framework.cassettes import CassetteMissError, CassetteStore
from eval_framework.llm_gateway import LLMGateway, ProviderCircuitBreaker
from eval_framework.rate_limiter import TokenBucketRateLimiter


class ScriptedGateway(LLMGateway):
    """Deterministic scripted LLMGateway recording every call and enforcing offline safety."""

    def __init__(
        self,
        handler: Callable[[str, str, str, bool], str] | None = None,
        *,
        scripts: list[tuple[str, str | Callable[[str, str, str, bool], str]]] | None = None,
        default_response: str = '{"score": 1.0, "explanation": "Scripted pass."}',
        circuit_breaker: ProviderCircuitBreaker | None = None,
        rate_limiter: TokenBucketRateLimiter | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self._scripts = scripts or []
        self._user_handler = handler
        self._default_response = default_response

        def _dispatch(model_spec: str, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
            self.calls.append(
                {
                    "model_spec": model_spec,
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "json_mode": json_mode,
                }
            )
            if self._user_handler is not None:
                return self._user_handler(model_spec, system_prompt, user_prompt, json_mode)
            combined = f"{system_prompt}\n{user_prompt}".lower()
            for needle, reply in self._scripts:
                if needle.lower() in combined:
                    return (
                        reply(model_spec, system_prompt, user_prompt, json_mode)
                        if callable(reply)
                        else reply
                    )
            return self._default_response

        super().__init__(
            mock_handler=_dispatch,
            circuit_breaker=circuit_breaker,
            rate_limiter=rate_limiter,
        )


def _http_error(status_code: int, headers: dict[str, str] | None = None) -> httpx.HTTPStatusError:
    req = httpx.Request("POST", "https://api.mock.local/v1/chat/completions")
    resp = httpx.Response(status_code=status_code, request=req, headers=headers or {})
    return httpx.HTTPStatusError(f"Injected HTTP {status_code}", request=req, response=resp)


class FaultInjectingGateway(LLMGateway):
    """Wraps a handler/gateway and injects 404, 429 + Retry-After, timeouts, or bad JSON on schedule."""

    def __init__(
        self,
        schedule: list[str | int | dict[str, Any]],
        *,
        fallback_response: str = '{"score": 1.0, "explanation": "Recovered."}',
        base_handler: Callable[[str, str, str, bool], str] | None = None,
        circuit_breaker: ProviderCircuitBreaker | None = None,
        rate_limiter: TokenBucketRateLimiter | None = None,
        max_retries: int = 3,
        sleep_fn: Callable[[float], Any] | None = None,
    ) -> None:
        self.schedule = list(schedule)
        self.attempt_count = 0
        self.recorded_delays: list[float] = []
        self._sleep_fn = sleep_fn

        def _handler(model_spec: str, sys_p: str, usr_p: str, json_mode: bool) -> str:
            idx = self.attempt_count
            self.attempt_count += 1
            fault = self.schedule[idx] if idx < len(self.schedule) else "ok"
            if fault == "ok" or fault == 200:
                return (
                    base_handler(model_spec, sys_p, usr_p, json_mode)
                    if base_handler is not None
                    else fallback_response
                )
            if fault == 404 or fault == "404":
                raise _http_error(404)
            if fault == 429 or fault == "429":
                raise _http_error(429, headers={"Retry-After": "1"})
            if isinstance(fault, dict) and fault.get("status") == 429:
                ra = str(fault.get("retry_after", "1"))
                raise _http_error(429, headers={"Retry-After": ra})
            if fault == "timeout":
                raise httpx.ReadTimeout("Injected timeout")
            if fault == "malformed_json":
                return "{not valid json"
            if isinstance(fault, Exception):
                raise fault
            return str(fault)

        super().__init__(
            mock_handler=_handler,
            circuit_breaker=circuit_breaker,
            rate_limiter=rate_limiter,
            max_retries=max_retries,
        )

    async def acomplete(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        if self._sleep_fn is None:
            return await super().acomplete(*args, **kwargs)
        orig_sleep = asyncio.sleep

        async def _fake_sleep(delay: float) -> None:
            self.recorded_delays.append(delay)
            res = self._sleep_fn(delay)
            if asyncio.iscoroutine(res):
                await res

        asyncio.sleep = _fake_sleep  # type: ignore[assignment]
        try:
            return await super().acomplete(*args, **kwargs)
        finally:
            asyncio.sleep = orig_sleep  # type: ignore[assignment]


class CassetteGateway(LLMGateway):
    """Strict record/replay cassette gateway failing explicitly on cache miss in replay mode."""

    def __init__(
        self,
        cassette_dir: Path | str,
        *,
        mode: Literal["replay", "record", "auto"] = "replay",
        mock_handler: Callable[[str, str, str, bool], str] | None = None,
    ) -> None:
        self.cassette_store = CassetteStore(Path(cassette_dir), mode=mode)
        super().__init__(mock_handler=mock_handler, cassette_store=self.cassette_store)


__all__ = ["CassetteGateway", "CassetteMissError", "FaultInjectingGateway", "ScriptedGateway"]
