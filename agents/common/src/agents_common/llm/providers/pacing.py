"""Pacing for accounts with a low quota, whichever provider they are with."""

from __future__ import annotations

import threading

from langchain_core.rate_limiters import InMemoryRateLimiter

from agents_common.llm.provider import Provider, ProviderReply, ProviderRequest


class PacedClient:
    """Spaces out requests to each model. Quotas count per model, so roles share its limiter."""

    def __init__(self, provider: Provider, requests_per_minute: float) -> None:
        self._provider = provider
        self._per_second = requests_per_minute / 60
        self._limiters: dict[str, InMemoryRateLimiter] = {}
        self._guard = threading.Lock()

    def send(self, request: ProviderRequest) -> ProviderReply:
        with self._guard:
            limiter = self._limiters.setdefault(
                request.model,
                InMemoryRateLimiter(requests_per_second=self._per_second, max_bucket_size=1),
            )
        limiter.acquire()
        return self._provider.send(request)
