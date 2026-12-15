"""Deterministic FakeClock and SeededRng fixtures."""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone


class FakeClock:
    """Controllable clock for circuit breaker, Retry-After, expiry, and retention tests."""

    def __init__(self, initial_epoch: float = 1_797_100_000.0) -> None:
        self._now = float(initial_epoch)

    def __call__(self) -> float:
        return self._now

    def monotonic(self) -> float:
        return self._now

    def now(self) -> float:
        return self._now

    def utc_now(self) -> datetime:
        return datetime.fromtimestamp(self._now, tz=timezone.utc)

    def utc_now_iso(self) -> str:
        return self.utc_now().isoformat()

    def advance(self, seconds: float) -> float:
        self._now += float(seconds)
        return self._now

    def advance_days(self, days: float) -> datetime:
        self._now += float(days) * 86400.0
        return self.utc_now()

    def iso_offset(self, seconds: float) -> str:
        return (self.utc_now() + timedelta(seconds=seconds)).isoformat()


class SeededRng:
    """Explicitly seeded RNG wrapper for deterministic sampling, bootstrap, and A/B interleaving."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.rng = random.Random(seed)

    def fork(self, offset: int = 1) -> random.Random:
        return random.Random(self.seed + offset)
