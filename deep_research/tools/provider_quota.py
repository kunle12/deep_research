"""Shared paid-provider attempt quota across search, blog, and rescue tools."""

from __future__ import annotations

import asyncio
from typing import Any

from deep_research.research.runtime import BudgetExceeded


class ProviderQuotaExceeded(RuntimeError):
    """A paid provider attempt would exceed the configured session cap."""


class ProviderQuota:
    """Counts actual HTTP attempts; a retry consumes another slot.

    The counter is shared per registry build (per research run). Each caller
    supplies its own cap, so Firecrawl search and scrape rescue share one count
    while enforcing their respective configured limits.
    """

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._counts: dict[str, int] = {}
        self.tracker: Any | None = None

    async def acquire(self, provider: str, limit: int | None) -> None:
        async with self._lock:
            count = self._counts.get(provider, 0)
            if limit is not None and count >= limit:
                raise ProviderQuotaExceeded(
                    f"{provider} session attempt quota exhausted ({count} >= {limit})"
                )
            self._counts[provider] = count + 1
            tracker = self.tracker
        if tracker is not None:
            try:
                await tracker.add_paid(1)
            except BudgetExceeded as exc:
                async with self._lock:
                    self._counts[provider] = max(0, self._counts.get(provider, 0) - 1)
                raise ProviderQuotaExceeded(f"run paid-attempt budget exhausted: {exc}") from exc

    async def count(self, provider: str) -> int:
        async with self._lock:
            return self._counts.get(provider, 0)


__all__ = ["ProviderQuota", "ProviderQuotaExceeded"]
