"""Provider-agnostic LLM Gateway enforcing Cross-Model Judge Isolation (Sec 6).

Supports `provider/model` routing across:
- `gemini/<model>`      (Google GenAI SDK via GEMINI_API_KEY)
- `ollama/<model>`      (Local Ollama HTTP API via OLLAMA_BASE_URL, zero cost)
- `groq/<model>`        (Groq OpenAI-compatible API via GROQ_API_KEY, fast free tier)
- `openai/<model>`      (OpenAI API via OPENAI_API_KEY)
- `openrouter/<model>`  (OpenRouter API via OPENROUTER_API_KEY)
- `anthropic/<model>`   (Anthropic Messages API via ANTHROPIC_API_KEY)
- `mock/<model>`        (Injectable deterministic mock handler for offline testing)
"""

from __future__ import annotations

import asyncio
import email.utils
import os
import random
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import httpx
from pydantic import BaseModel, Field

from eval_framework.rate_limiter import TokenBucketRateLimiter


class CrossModelIsolationError(ValueError):
    """Raised when an LLM-as-a-judge shares a model family with the Generator Agent."""


class CircuitOpenError(RuntimeError):
    """Raised when a provider's circuit breaker is open due to consecutive upstream failures."""


RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


class RetryableProviderError(RuntimeError):
    """Transient upstream provider error (e.g. HTTP 429/503) eligible for backoff retry."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 429,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds


def parse_retry_after(header_value: str | None) -> float | None:
    """Parse HTTP Retry-After header (delta-seconds or HTTP-date) into non-negative seconds."""
    if not header_value:
        return None
    raw = header_value.strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError):
        return None


class ProviderCircuitBreaker:
    """Per-provider sliding-window circuit breaker with half-open probe & injectable clock (T35-2-6)."""

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        window_seconds: float = 60.0,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.window_seconds = window_seconds
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock or time.monotonic
        self._failure_timestamps: dict[str, list[float]] = {}
        self._opened_until: dict[str, float] = {}
        self._half_open_probe_in_flight: dict[str, bool] = {}

    def _prune_window(self, provider: str, now: float) -> list[float]:
        cutoff = now - self.window_seconds
        stamps = [ts for ts in self._failure_timestamps.get(provider, []) if ts >= cutoff]
        self._failure_timestamps[provider] = stamps
        return stamps

    def before_call(self, provider: str) -> None:
        now = self._clock()
        until = self._opened_until.get(provider)
        if until is None:
            return
        if until > now:
            remaining = round(until - now, 1)
            raise CircuitOpenError(
                f"Circuit breaker OPEN for provider '{provider}' ({remaining}s cooldown remaining)."
            )
        # Cooldown elapsed: allow exactly one half-open probe call.
        if self._half_open_probe_in_flight.get(provider, False):
            raise CircuitOpenError(
                f"Circuit breaker HALF-OPEN probe already in flight for provider '{provider}'."
            )
        self._half_open_probe_in_flight[provider] = True

    def record_success(self, provider: str) -> None:
        self._failure_timestamps[provider] = []
        self._opened_until.pop(provider, None)
        self._half_open_probe_in_flight.pop(provider, None)

    def record_failure(self, provider: str) -> bool:
        now = self._clock()
        if self._half_open_probe_in_flight.pop(provider, False):
            self._opened_until[provider] = now + self.cooldown_seconds
            return True
        stamps = self._prune_window(provider, now)
        stamps.append(now)
        self._failure_timestamps[provider] = stamps
        if len(stamps) >= self.failure_threshold:
            self._opened_until[provider] = now + self.cooldown_seconds
            return True
        return False

    def is_open(self, provider: str) -> bool:
        until = self._opened_until.get(provider)
        if until is None:
            return False
        now = self._clock()
        if until > now:
            return True
        return bool(self._half_open_probe_in_flight.get(provider, False))

    def status(self) -> dict[str, dict[str, Any]]:
        now = self._clock()
        providers = set(self._failure_timestamps.keys()) | set(self._opened_until.keys())
        return {
            p: {
                "consecutive_failures": len(self._prune_window(p, now)),
                "open": self.is_open(p),
                "cooldown_remaining_s": round(max(0.0, self._opened_until.get(p, 0.0) - now), 1),
            }
            for p in sorted(providers)
        }


class LLMCallResponse(BaseModel):
    """Normalized LLM completion response with cost, token, and latency telemetry."""

    text: str
    model_spec: str
    provider: str
    model_family: str
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


# Approximate per-1M token USD pricing (input, output) for cost tracking & SLA gates.
# Local Ollama models have $0.00 API cost.
ESTIMATED_PRICE_PER_1M: dict[str, tuple[float, float]] = {
    "gemini": (0.10, 0.40),
    "ollama": (0.0, 0.0),
    "groq": (0.05, 0.08),
    "openai": (0.15, 0.60),
    "anthropic": (0.25, 1.25),
    "openrouter": (0.10, 0.40),
    "mock": (0.0, 0.0),
}


def parse_model_spec(model_spec: str) -> tuple[str, str]:
    """Parse 'provider/model_name' into (provider, model_name)."""
    if "/" in model_spec:
        provider, model_name = model_spec.split("/", 1)
        return provider.strip().lower(), model_name.strip()
    lower = model_spec.lower()
    if lower.startswith("gemini"):
        return "gemini", model_spec
    if lower.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai", model_spec
    if lower.startswith("claude"):
        return "anthropic", model_spec
    return "ollama", model_spec


def extract_model_family(model_spec: str) -> str:
    """Identify the underlying model family to enforce cross-model isolation."""
    provider, model_name = parse_model_spec(model_spec)
    lower = model_name.lower()
    if "gemini" in lower or "gemma" in lower:
        return "google_gemini"
    if "qwen" in lower:
        return "alibaba_qwen"
    if "llama" in lower:
        return "meta_llama"
    if "claude" in lower:
        return "anthropic_claude"
    if "gpt" in lower or lower.startswith(("o1", "o3", "o4")):
        return "openai_gpt"
    if "mistral" in lower or "mixtral" in lower:
        return "mistral"
    if "deepseek" in lower:
        return "deepseek"
    if provider == "mock":
        return f"mock_{lower}"
    return f"{provider}_{lower.split(':')[0].split('-')[0]}"


def assert_cross_model_isolation(
    generator_model: str,
    judge_model: str,
    *,
    enforce: bool = True,
) -> tuple[str, str]:
    """Verify generator and judge belong to distinct model families."""
    gen_family = extract_model_family(generator_model)
    judge_family = extract_model_family(judge_model)
    if enforce and gen_family == judge_family:
        raise CrossModelIsolationError(
            f"Cross-Model Isolation violation: generator '{generator_model}' "
            f"(family={gen_family}) and judge '{judge_model}' (family={judge_family}) "
            "must use distinct model families."
        )
    return gen_family, judge_family


def assert_attribution_isolation(
    *,
    generator_model: str,
    judge_models: list[str] | tuple[str, ...],
    attribution_model: str,
    enforce: bool = True,
) -> str:
    """Verify Attribution LLM comes from a family distinct from both Generator and Judges (R2.2)."""
    attr_family = extract_model_family(attribution_model)
    if not enforce:
        return attr_family
    gen_family = extract_model_family(generator_model)
    if attr_family == gen_family:
        raise CrossModelIsolationError(
            f"Attribution model '{attribution_model}' (family={attr_family}) cannot match "
            f"generator '{generator_model}' (family={gen_family})."
        )
    for jm in judge_models:
        j_family = extract_model_family(jm)
        if attr_family == j_family:
            raise CrossModelIsolationError(
                f"Attribution model '{attribution_model}' (family={attr_family}) cannot match "
                f"judge '{jm}' (family={j_family})."
            )
    return attr_family


def assert_simulator_isolation(
    *,
    generator_model: str,
    judge_models: list[str] | tuple[str, ...],
    simulator_model: str,
    strict_provider_isolation: bool = False,
    enforce: bool = True,
) -> str:
    """Verify UserSimulator LLM comes from a distinct family (and optionally distinct provider) (R5.3)."""
    sim_family = extract_model_family(simulator_model)
    sim_provider, _ = parse_model_spec(simulator_model)
    if not enforce:
        return sim_family
    for label, target in [("generator", generator_model)] + [("judge", j) for j in judge_models]:
        t_family = extract_model_family(target)
        t_provider, _ = parse_model_spec(target)
        if sim_family == t_family:
            raise CrossModelIsolationError(
                f"UserSimulator '{simulator_model}' (family={sim_family}) cannot match "
                f"{label} '{target}' (family={t_family})."
            )
        if strict_provider_isolation and sim_provider == t_provider:
            raise CrossModelIsolationError(
                f"Strict UserSimulator provider isolation: simulator provider '{sim_provider}' "
                f"cannot match {label} provider '{t_provider}'."
            )
    return sim_family


def estimate_cost_usd(provider: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_price, out_price = ESTIMATED_PRICE_PER_1M.get(provider, (0.10, 0.40))
    cost = (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000.0
    return round(cost, 8)


MockHandler = Callable[[str, str, str, bool], str | LLMCallResponse]


class LLMGateway:
    """Unified async/sync LLM router with cross-model verification and telemetry."""

    def __init__(
        self,
        *,
        ollama_base_url: str | None = None,
        mock_handler: MockHandler | None = None,
        timeout_seconds: float = 60.0,
        circuit_breaker: ProviderCircuitBreaker | None = None,
        max_retries: int = 3,
        base_backoff_seconds: float = 0.5,
        max_backoff_seconds: float = 15.0,
        jitter_ratio: float = 0.25,
        cassette_store: Any | None = None,
        cost_cap_usd: float | None = None,
        rate_limiter: TokenBucketRateLimiter | None = None,
    ) -> None:
        self.ollama_base_url = (
            ollama_base_url or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434"
        ).rstrip("/")
        self._mock_handler = mock_handler
        self.timeout_seconds = timeout_seconds
        self.circuit_breaker = circuit_breaker or ProviderCircuitBreaker()
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self.max_backoff_seconds = max_backoff_seconds
        self.jitter_ratio = jitter_ratio
        self.cassette_store = cassette_store
        self.cost_cap_usd = cost_cap_usd
        self.rate_limiter = rate_limiter
        self.total_cost_usd: float = 0.0

    def _compute_retry_delay(
        self, attempt: int, retry_after_seconds: float | None = None
    ) -> float:
        exp_delay = self.base_backoff_seconds * (2**attempt)
        jitter = random.uniform(0.0, exp_delay * self.jitter_ratio)
        delay = exp_delay + jitter
        if retry_after_seconds is not None:
            delay = max(delay, retry_after_seconds)
        return min(self.max_backoff_seconds, max(0.0, delay))

    @staticmethod
    def _extract_retryable(exc: Exception) -> tuple[bool, float | None]:
        if isinstance(exc, RetryableProviderError):
            return True, exc.retry_after_seconds
        if isinstance(exc, httpx.HTTPStatusError):
            code = exc.response.status_code
            if code in RETRYABLE_HTTP_STATUSES:
                return True, parse_retry_after(exc.response.headers.get("Retry-After"))
            return False, None
        if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
            return True, None
        # Google GenAI SDK errors expose `.code` (e.g. 429/503)
        code = getattr(exc, "code", None)
        if isinstance(code, int) and code in RETRYABLE_HTTP_STATUSES:
            return True, None
        return False, None

    async def acomplete(
        self,
        *,
        model_spec: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
        json_mode: bool = False,
        timeout_seconds: float | None = None,
    ) -> LLMCallResponse:
        from eval_framework.telemetry import get_telemetry

        provider, model_name = parse_model_spec(model_spec)
        family = extract_model_family(model_spec)
        with get_telemetry().start_span(
            "gen_ai.chat",
            {
                "gen_ai.operation.name": "chat",
                "gen_ai.system": provider,
                "gen_ai.request.model": model_name,
                "gen_ai.request.temperature": temperature,
                "gen_ai.request.max_tokens": max_output_tokens,
                "gen_ai.prompt.preview": user_prompt[:512],
                "eval.model_family": family,
            },
        ) as llm_span:
            result = await self._acomplete_inner(
                model_spec=model_spec,
                provider=provider,
                model_name=model_name,
                family=family,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                json_mode=json_mode,
                timeout_seconds=timeout_seconds,
            )
            llm_span.set_attributes(
                {
                    "gen_ai.usage.input_tokens": result.prompt_tokens,
                    "gen_ai.usage.output_tokens": result.completion_tokens,
                    "eval.cost_usd": result.cost_usd,
                    "eval.latency_ms": result.latency_ms,
                    "gen_ai.completion.preview": result.text[:512],
                }
            )
            return result

    async def _acomplete_inner(
        self,
        *,
        model_spec: str,
        provider: str,
        model_name: str,
        family: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
        json_mode: bool = False,
        timeout_seconds: float | None = None,
    ) -> LLMCallResponse:
        timeout = timeout_seconds or self.timeout_seconds
        last_retry_delays: list[float] = []

        # Cassette replay (CI T1 deterministic offline mode)
        if self.cassette_store is not None and self.cassette_store.mode in {"replay", "auto"}:
            cached = self.cassette_store.get(
                model_spec=model_spec,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                json_mode=json_mode,
            )
            if cached is not None:
                return cached
            if self.cassette_store.mode == "replay":
                from eval_framework.cassettes import CassetteMissError

                raise CassetteMissError(
                    f"Cassette miss in replay mode for model '{model_spec}'."
                )

        if self.cost_cap_usd is not None and self.total_cost_usd >= self.cost_cap_usd:
            raise RuntimeError(
                f"LLMGateway cost cap exceeded: ${self.total_cost_usd:.4f} >= ${self.cost_cap_usd:.4f}."
            )

        self.circuit_breaker.before_call(provider)

        for attempt in range(self.max_retries + 1):
            if self.rate_limiter is not None:
                await self.rate_limiter.acquire(provider, model_name)
            t0 = time.perf_counter()
            try:
                if provider == "mock":
                    if self._mock_handler is None:
                        raise RuntimeError(
                            f"Mock model '{model_spec}' requested but no mock_handler was provided."
                        )
                    res = self._mock_handler(model_spec, system_prompt, user_prompt, json_mode)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if isinstance(res, LLMCallResponse):
                        result = res
                    else:
                        prompt_tok = max(1, (len(system_prompt) + len(user_prompt)) // 4)
                        comp_tok = max(1, len(res) // 4)
                        result = LLMCallResponse(
                            text=res,
                            model_spec=model_spec,
                            provider="mock",
                            model_family=family,
                            latency_ms=round(elapsed_ms, 2),
                            prompt_tokens=prompt_tok,
                            completion_tokens=comp_tok,
                            total_tokens=prompt_tok + comp_tok,
                            cost_usd=0.0,
                        )
                elif provider == "gemini":
                    result = await asyncio.wait_for(
                        asyncio.to_thread(
                            self._call_gemini_sync,
                            model_spec,
                            model_name,
                            family,
                            system_prompt,
                            user_prompt,
                            temperature,
                            max_output_tokens,
                            json_mode,
                        ),
                        timeout=timeout,
                    )
                elif provider == "ollama":
                    result = await self._call_ollama_async(
                        model_spec=model_spec,
                        model_name=model_name,
                        family=family,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                        json_mode=json_mode,
                        timeout=timeout,
                    )
                elif provider in {"groq", "openai", "openrouter"}:
                    result = await self._call_openai_compat_async(
                        provider=provider,
                        model_spec=model_spec,
                        model_name=model_name,
                        family=family,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                        json_mode=json_mode,
                        timeout=timeout,
                    )
                elif provider == "anthropic":
                    result = await self._call_anthropic_async(
                        model_spec=model_spec,
                        model_name=model_name,
                        family=family,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                        timeout=timeout,
                    )
                else:
                    raise ValueError(
                        f"Unsupported LLM provider '{provider}' in model spec '{model_spec}'."
                    )

                self.circuit_breaker.record_success(provider)
                if self.rate_limiter is not None:
                    self.rate_limiter.record_success(provider, model_name)
                self.total_cost_usd = round(self.total_cost_usd + result.cost_usd, 8)
                if last_retry_delays:
                    result.raw_metadata["retry_count"] = len(last_retry_delays)
                    result.raw_metadata["retry_delays_s"] = [round(d, 4) for d in last_retry_delays]
                if self.cassette_store is not None and self.cassette_store.mode in {
                    "record",
                    "auto",
                }:
                    self.cassette_store.save(
                        model_spec=model_spec,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        json_mode=json_mode,
                        response=result,
                    )
                return result
            except Exception as exc:
                is_retryable, retry_after = self._extract_retryable(exc)
                if is_retryable and self.rate_limiter is not None:
                    self.rate_limiter.record_rate_limit(
                        provider, model_name, retry_after_seconds=retry_after
                    )
                if is_retryable and attempt < self.max_retries:
                    delay = self._compute_retry_delay(attempt, retry_after)
                    last_retry_delays.append(delay)
                    await asyncio.sleep(delay)
                    continue
                self.circuit_breaker.record_failure(provider)
                raise

        raise RuntimeError(f"LLMGateway exhausted retries for '{model_spec}'.")

    def complete(
        self,
        *,
        model_spec: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
        json_mode: bool = False,
        timeout_seconds: float | None = None,
    ) -> LLMCallResponse:
        return asyncio.run(
            self.acomplete(
                model_spec=model_spec,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                json_mode=json_mode,
                timeout_seconds=timeout_seconds,
            )
        )

    def _call_gemini_sync(
        self,
        model_spec: str,
        model_name: str,
        family: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_output_tokens: int,
        json_mode: bool,
    ) -> LLMCallResponse:
        from google import genai
        from google.genai import types

        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for Gemini provider.")

        t0 = time.perf_counter()
        client = genai.Client(api_key=api_key)
        cfg_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }
        if json_mode:
            cfg_kwargs["response_mime_type"] = "application/json"

        response = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        meta = getattr(response, "usage_metadata", None)
        p_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
        c_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
        t_tok = int(getattr(meta, "total_token_count", p_tok + c_tok) or (p_tok + c_tok))
        return LLMCallResponse(
            text=(response.text or "").strip(),
            model_spec=model_spec,
            provider="gemini",
            model_family=family,
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            cost_usd=estimate_cost_usd("gemini", p_tok, c_tok),
        )

    async def _call_ollama_async(
        self,
        *,
        model_spec: str,
        model_name: str,
        family: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_output_tokens: int,
        json_mode: bool,
        timeout: float,
    ) -> LLMCallResponse:
        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "model": model_name,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "temperature": temperature,
                "num_predict": max_output_tokens,
            },
        }
        if json_mode:
            payload["format"] = "json"

        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{self.ollama_base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        text = (data.get("message", {}).get("content") or "").strip()
        p_tok = int(data.get("prompt_eval_count") or 0)
        c_tok = int(data.get("eval_count") or 0)
        return LLMCallResponse(
            text=text,
            model_spec=model_spec,
            provider="ollama",
            model_family=family,
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            cost_usd=0.0,
        )

    async def _call_openai_compat_async(
        self,
        *,
        provider: str,
        model_spec: str,
        model_name: str,
        family: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_output_tokens: int,
        json_mode: bool,
        timeout: float,
    ) -> LLMCallResponse:
        endpoints = {
            "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1/chat/completions"),
            "openai": ("OPENAI_API_KEY", "https://api.openai.com/v1/chat/completions"),
            "openrouter": ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1/chat/completions"),
        }
        env_var, url = endpoints[provider]
        api_key = os.getenv(env_var)
        if not api_key:
            raise ValueError(f"{env_var} is required for provider '{provider}'.")

        t0 = time.perf_counter()
        effective_max_tokens = max_output_tokens
        payload: dict[str, Any] = {
            "model": model_name,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        # Reasoning models (e.g. Groq openai/gpt-oss-*) share token budget with thinking tokens
        if provider == "groq" and "gpt-oss" in model_name.lower():
            effective_max_tokens = max(max_output_tokens, 1024)
            payload["reasoning_effort"] = "low" if max_output_tokens <= 512 else "medium"
        payload["max_tokens"] = effective_max_tokens
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.is_error:
                msg = (
                    f"{provider} API error {resp.status_code} for model '{model_name}': "
                    f"{resp.text[:500]}"
                )
                if resp.status_code in RETRYABLE_HTTP_STATUSES:
                    raise RetryableProviderError(
                        msg,
                        status_code=resp.status_code,
                        retry_after_seconds=parse_retry_after(resp.headers.get("Retry-After")),
                    )
                raise RuntimeError(msg)
            data = resp.json()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        text = (data["choices"][0]["message"]["content"] or "").strip()
        usage = data.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens") or 0)
        c_tok = int(usage.get("completion_tokens") or 0)
        t_tok = int(usage.get("total_tokens") or (p_tok + c_tok))
        return LLMCallResponse(
            text=text,
            model_spec=model_spec,
            provider=provider,
            model_family=family,
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            cost_usd=estimate_cost_usd(provider, p_tok, c_tok),
        )

    async def _call_anthropic_async(
        self,
        *,
        model_spec: str,
        model_name: str,
        family: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_output_tokens: int,
        timeout: float,
    ) -> LLMCallResponse:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required for provider 'anthropic'.")

        t0 = time.perf_counter()
        payload = {
            "model": model_name,
            "max_tokens": max_output_tokens,
            "temperature": temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                "https://api.anthropic.com/v1/messages", headers=headers, json=payload
            )
            resp.raise_for_status()
            data = resp.json()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        blocks = data.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
        usage = data.get("usage") or {}
        p_tok = int(usage.get("input_tokens") or 0)
        c_tok = int(usage.get("output_tokens") or 0)
        return LLMCallResponse(
            text=text,
            model_spec=model_spec,
            provider="anthropic",
            model_family=family,
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            cost_usd=estimate_cost_usd("anthropic", p_tok, c_tok),
        )
