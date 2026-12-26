"""Persistent client-side RPM / TPM / RPD rate limiter backed by SQLite usage ledger."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime

from benchqa.generation.cache import GenerationStore


class QuotaExhaustedError(RuntimeError):
    """Raised when RPD, RPM/TPM wait cap, token ceiling, or ledger checks fail closed."""


class RateLimiter:
    """Enforces sequential pacing against RPM, TPM, and RPD limits using SQLite history.

    Fail-closed contract:
    - Never bypasses RPM or TPM after exhausting bounded wait retries.
    - Never proceeds if a single request's reserved token estimate exceeds `tokens_per_minute`.
    - Never proceeds if SQLite quota accounting cannot be read.
    """

    def __init__(
        self,
        store: GenerationStore,
        provider: str,
        requests_per_minute: int,
        requests_per_day: int,
        tokens_per_minute: int,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.time,
        max_wait_cycles: int = 30,
    ) -> None:
        self.store = store
        self.provider = provider
        self.rpm = requests_per_minute
        self.rpd = requests_per_day
        self.tpm = tokens_per_minute
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._max_wait_cycles = max_wait_cycles

    def acquire(self, estimated_tokens: int = 0) -> float:
        """Reserve pacing slot under RPD/RPM/TPM; fail closed if limits cannot be satisfied.

        Returns total seconds waited.
        """
        if estimated_tokens < 0:
            raise ValueError(f"estimated_tokens must be non-negative, got {estimated_tokens}.")
        if estimated_tokens > self.tpm:
            raise QuotaExhaustedError(
                f"Single request token reservation ({estimated_tokens}) exceeds configured "
                f"TPM limit ({self.tpm}) for provider '{self.provider}'."
            )

        waited = 0.0
        try:
            now = self._clock()
            utc_date = datetime.fromtimestamp(now, tz=UTC).strftime("%Y-%m-%d")
            daily_used_utc = self.store.count_requests_on_date(self.provider, utc_date)
            # Conservative rolling 24h guard prevents premature reset vs provider's
            # midnight Pacific Time (UTC-8 PST / UTC-7 PDT) RPD reset schedule.
            rolling_24h_used = self.store.count_requests_since(self.provider, now - 86_400.0)
            daily_used = max(daily_used_utc, rolling_24h_used)
        except Exception as exc:
            raise QuotaExhaustedError(
                f"Fail-closed: unable to verify daily quota ledger for '{self.provider}': {exc}"
            ) from exc

        # 1. Hard daily quota check (never sleep overnight silently)
        if daily_used >= self.rpd:
            raise QuotaExhaustedError(
                f"Daily quota exhausted for provider '{self.provider}' "
                f"(utc_date={utc_date}: {daily_used_utc}, rolling_24h: {rolling_24h_used}) "
                f">= {self.rpd} requests."
            )

        # 2. Sliding 60-second RPM & TPM pacing with fail-closed exhaustion guard
        min_interval = 60.0 / max(1, self.rpm)
        for _ in range(self._max_wait_cycles):
            try:
                now = self._clock()
                recent_reqs = self.store.count_requests_since(self.provider, now - 60.0)
                recent_toks = self.store.count_tokens_since(self.provider, now - 60.0)
            except Exception as exc:
                raise QuotaExhaustedError(
                    f"Fail-closed: unable to read rolling RPM/TPM ledger for '{self.provider}': "
                    f"{exc}"
                ) from exc

            if recent_reqs < self.rpm and (recent_toks + estimated_tokens) <= self.tpm:
                return round(waited, 3)

            wait_s = max(min_interval, 5.0)
            self._sleep(wait_s)
            waited += wait_s

        # Final re-check after final wait before failing closed
        try:
            now = self._clock()
            recent_reqs = self.store.count_requests_since(self.provider, now - 60.0)
            recent_toks = self.store.count_tokens_since(self.provider, now - 60.0)
        except Exception as exc:
            raise QuotaExhaustedError(
                f"Fail-closed: unable to re-verify RPM/TPM ledger for '{self.provider}': {exc}"
            ) from exc

        if recent_reqs < self.rpm and (recent_toks + estimated_tokens) <= self.tpm:
            return round(waited, 3)

        raise QuotaExhaustedError(
            f"Fail-closed: RPM/TPM pacing window remained saturated for '{self.provider}' "
            f"(recent_reqs={recent_reqs}/{self.rpm}, "
            f"recent_toks+est={recent_toks + estimated_tokens}/{self.tpm})."
        )
