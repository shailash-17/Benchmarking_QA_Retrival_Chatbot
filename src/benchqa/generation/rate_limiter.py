"""Persistent client-side RPM / TPM / RPD rate limiter backed by SQLite usage ledger."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime

from benchqa.generation.cache import GenerationStore


class QuotaExhaustedError(RuntimeError):
    """Raised when daily request quota (RPD) or hard run request budget is exhausted."""


class RateLimiter:
    """Enforces sequential pacing against RPM, TPM, and RPD limits using SQLite history."""

    def __init__(
        self,
        store: GenerationStore,
        provider: str,
        requests_per_minute: int,
        requests_per_day: int,
        tokens_per_minute: int,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.store = store
        self.provider = provider
        self.rpm = requests_per_minute
        self.rpd = requests_per_day
        self.tpm = tokens_per_minute
        self._sleep = sleep_fn
        self._clock = clock_fn

    def acquire(self, estimated_tokens: int = 0) -> float:
        """Wait until RPM/TPM allow a request; raise `QuotaExhaustedError` if RPD is exhausted.

        Returns total seconds waited.
        """
        waited = 0.0
        now = self._clock()
        utc_date = datetime.fromtimestamp(now, tz=UTC).strftime("%Y-%m-%d")

        # 1. Hard daily quota check (never sleep overnight silently)
        daily_used = self.store.count_requests_on_date(self.provider, utc_date)
        if daily_used >= self.rpd:
            raise QuotaExhaustedError(
                f"Daily quota exhausted for provider '{self.provider}' "
                f"on {utc_date}: {daily_used}/{self.rpd} requests used."
            )

        # 2. Sliding 60-second RPM & TPM pacing
        min_interval = 60.0 / max(1, self.rpm)
        for _ in range(30):
            now = self._clock()
            recent_reqs = self.store.count_requests_since(self.provider, now - 60.0)
            recent_toks = self.store.count_tokens_since(self.provider, now - 60.0)
            if recent_reqs < self.rpm and (recent_toks + estimated_tokens) <= self.tpm:
                break
            wait_s = max(min_interval, 5.0)
            self._sleep(wait_s)
            waited += wait_s

        return round(waited, 3)
