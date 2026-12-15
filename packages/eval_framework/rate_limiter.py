"""Shared Provider/Model Token Bucket Rate Limiter & Bounded Judge Concurrency (Wave C — C4).

Prevents 429 bursts from cascading into verifier errors by:
1. Enforcing a shared async token bucket per `(provider, model)` with AIMD throttling:
   on any 429 burst, `record_rate_limit()` pauses new dispatches for `retry_after` and
   multiplicatively cuts refill rate across all concurrent callers, recovering gradually
   as calls succeed.
2. Bounding total concurrent LLM judge calls via `JudgeConcurrencyLimiter` inside
   `VerifierEngine`, regardless of how many Stage 2 jobs or benchmark trials run at once.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any


@dataclass
class _BucketState:
    configured_rps: float
    effective_rps: float
    min_rps: float
    burst: float
    tokens: float
    last_refill: float
    cooldown_until: float = 0.0
    rate_limit_events: int = 0
    total_wait_seconds: float = 0.0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class TokenBucketRateLimiter:
    """Shared async token bucket keyed by (provider, model) with adaptive 429 throttling."""

    def __init__(
        self,
        *,
        default_rps: float | None = None,
        default_burst: float | None = None,
        min_rps: float = 0.5,
        default_429_cooldown_seconds: float = 0.25,
        limits: dict[tuple[str, str], tuple[float, float]] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.default_rps = max(
            0.1,
            float(default_rps if default_rps is not None else os.getenv("EVAL_RATE_LIMIT_RPS", "50.0")),
        )
        self.default_burst = max(
            1.0,
            float(
                default_burst
                if default_burst is not None
                else os.getenv("EVAL_RATE_LIMIT_BURST", str(self.default_rps))
            ),
        )
        self.min_rps = max(0.05, float(min_rps))
        self.default_429_cooldown_seconds = max(0.01, float(default_429_cooldown_seconds))
        self._limits = {
            (p.strip().lower(), m.strip().lower()): (max(0.1, float(rps)), max(1.0, float(burst)))
            for (p, m), (rps, burst) in (limits or {}).items()
        }
        self._buckets: dict[tuple[str, str], _BucketState] = {}
        self._clock = clock or time.monotonic

    def _get_bucket(self, provider: str, model_name: str) -> _BucketState:
        key = (provider.strip().lower(), model_name.strip().lower())
        bucket = self._buckets.get(key)
        if bucket is None:
            rps, burst = self._limits.get(key, (self.default_rps, self.default_burst))
            now = self._clock()
            bucket = _BucketState(
                configured_rps=rps,
                effective_rps=rps,
                min_rps=min(self.min_rps, rps),
                burst=burst,
                tokens=burst,
                last_refill=now,
            )
            self._buckets[key] = bucket
        return bucket

    async def acquire(self, provider: str, model_name: str, *, tokens: float = 1.0) -> float:
        """Acquire `tokens` for `(provider, model_name)`, sleeping smoothly if throttled."""
        bucket = self._get_bucket(provider, model_name)
        waited = 0.0
        while True:
            sleep_for = 0.0
            async with bucket.lock:
                now = self._clock()
                if now < bucket.cooldown_until:
                    sleep_for = bucket.cooldown_until - now
                else:
                    elapsed = max(0.0, now - bucket.last_refill)
                    bucket.tokens = min(bucket.burst, bucket.tokens + elapsed * bucket.effective_rps)
                    bucket.last_refill = now
                    if bucket.tokens >= tokens:
                        bucket.tokens -= tokens
                        bucket.total_wait_seconds += waited
                        return waited
                    deficit = tokens - bucket.tokens
                    sleep_for = deficit / max(bucket.effective_rps, 0.05)

            await asyncio.sleep(sleep_for)
            waited += sleep_for

    def record_rate_limit(
        self,
        provider: str,
        model_name: str,
        *,
        retry_after_seconds: float | None = None,
    ) -> None:
        """Throttle shared bucket on a 429 burst (AIMD multiplicative decrease + cooldown)."""
        bucket = self._get_bucket(provider, model_name)
        now = time.monotonic()
        cooldown = (
            float(retry_after_seconds)
            if retry_after_seconds is not None and retry_after_seconds > 0
            else self.default_429_cooldown_seconds
        )
        bucket.tokens = 0.0
        bucket.last_refill = now
        bucket.cooldown_until = max(bucket.cooldown_until, now + cooldown)
        bucket.effective_rps = max(bucket.min_rps, round(bucket.effective_rps * 0.5, 4))
        bucket.rate_limit_events += 1

    def record_success(self, provider: str, model_name: str) -> None:
        """Gradually restore effective refill rate after successful provider calls."""
        bucket = self._get_bucket(provider, model_name)
        if bucket.effective_rps < bucket.configured_rps:
            step = max(0.25, bucket.configured_rps * 0.1)
            bucket.effective_rps = min(bucket.configured_rps, round(bucket.effective_rps + step, 4))

    def stats(self, provider: str, model_name: str) -> dict[str, Any]:
        bucket = self._get_bucket(provider, model_name)
        return {
            "provider": provider.strip().lower(),
            "model": model_name.strip().lower(),
            "configured_rps": bucket.configured_rps,
            "effective_rps": bucket.effective_rps,
            "burst": bucket.burst,
            "tokens_available": round(bucket.tokens, 4),
            "rate_limit_events": bucket.rate_limit_events,
            "total_wait_seconds": round(bucket.total_wait_seconds, 4),
        }


class JudgeConcurrencyLimiter:
    """Shared bounded concurrency gate for LLM-as-a-Judge verifier calls."""

    def __init__(self, max_concurrency: int | None = None) -> None:
        resolved = (
            max_concurrency
            if max_concurrency is not None
            else int(os.getenv("EVAL_MAX_JUDGE_CONCURRENCY", "4"))
        )
        self.max_concurrency = max(1, int(resolved))
        self._sem = asyncio.Semaphore(self.max_concurrency)
        self.active = 0
        self.peak_active = 0
        self.total_acquisitions = 0

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        async with self._sem:
            self.active += 1
            self.total_acquisitions += 1
            self.peak_active = max(self.peak_active, self.active)
            try:
                yield
            finally:
                self.active -= 1
