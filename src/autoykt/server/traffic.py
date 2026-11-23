"""Process-wide request pacing and transient-error backoff."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from email.utils import parsedate_to_datetime
import random
import time
from typing import Awaitable, Callable


SAFE_RETRY_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def retry_after_seconds(
    value: str | None, *, now: float | None = None
) -> float:
    """Parse either delta-seconds or an HTTP-date Retry-After value."""
    if not value:
        return 0
    normalized = value.strip()
    try:
        return max(0.0, float(normalized))
    except ValueError:
        pass
    try:
        deadline = parsedate_to_datetime(normalized).timestamp()
    except (TypeError, ValueError, OverflowError):
        return 0
    return max(0.0, deadline - (time.time() if now is None else now))


class RequestGovernor:
    """Apply one concurrency, rate, cooldown and jitter policy per client."""

    def __init__(
        self,
        policy,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
        randomizer: random.Random | None = None,
    ):
        self.policy = policy
        self._clock = clock
        self._sleep = sleeper
        self._random = randomizer or random.Random()
        self._gate = asyncio.Semaphore(policy.max_concurrency)
        self._tokens = float(policy.burst)
        self._updated = clock()
        self._cooldown_until = 0.0
        self._failure_streak = 0

    @property
    def enabled(self) -> bool:
        """Whether traffic governance is active."""
        return self.policy.enabled

    @property
    def retry_attempts(self) -> int:
        """Maximum transparent retries for a safe request method."""
        return self.policy.retry_attempts if self.enabled else 0

    def retryable_response(self, method: str, status: int) -> bool:
        """Retry only read-like methods; write outcomes remain caller-owned."""
        return (
            self.enabled
            and method.upper() in SAFE_RETRY_METHODS
            and (status == 429 or 500 <= status < 600)
        )

    @asynccontextmanager
    async def slot(self):
        """Acquire one governed outbound slot."""
        if not self.enabled:
            yield
            return
        async with self._gate:
            await self._wait_for_cooldown()
            await self._take_token()
            yield

    def observe(self, status: int, headers=None) -> float:
        """Update global cooldown from one completed HTTP response."""
        if not self.enabled:
            return 0
        if status < 400:
            self._failure_streak = 0
            return 0
        if status != 429 and not 500 <= status < 600:
            return 0
        self._failure_streak += 1
        server_delay = retry_after_seconds(
            headers.get("Retry-After") if headers is not None else None,
            now=time.time(),
        )
        if status == 429:
            base = min(
                self.policy.rate_limit_max_cooldown_seconds,
                self.policy.rate_limit_cooldown_seconds
                * (2 ** min(self._failure_streak - 1, 10)),
            )
        else:
            base = min(
                self.policy.retry_max_seconds,
                self.policy.retry_base_seconds
                * (2 ** min(self._failure_streak - 1, 10)),
            )
        delay = max(server_delay, base)
        if not server_delay and self.policy.jitter_ratio:
            delay += delay * self._random.uniform(0, self.policy.jitter_ratio)
        self._cooldown_until = max(self._cooldown_until, self._clock() + delay)
        return delay

    def jitter(self, seconds: float) -> float:
        """Return the requested delay plus bounded positive jitter."""
        if not self.enabled or seconds <= 0 or not self.policy.jitter_ratio:
            return seconds
        return seconds + seconds * self._random.uniform(
            0, self.policy.jitter_ratio
        )

    async def _wait_for_cooldown(self):
        while True:
            remaining = self._cooldown_until - self._clock()
            if remaining <= 0:
                return
            await self._sleep(remaining)

    async def _take_token(self):
        while True:
            current = self._clock()
            elapsed = max(0.0, current - self._updated)
            self._updated = current
            self._tokens = min(
                float(self.policy.burst),
                self._tokens + elapsed * self.policy.requests_per_second,
            )
            if self._tokens >= 1:
                self._tokens -= 1
                return
            wait = (1 - self._tokens) / self.policy.requests_per_second
            if self.policy.jitter_ratio:
                wait += wait * self._random.uniform(0, self.policy.jitter_ratio)
            await self._sleep(wait)
