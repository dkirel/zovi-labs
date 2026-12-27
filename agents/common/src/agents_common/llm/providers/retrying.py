"""Retries for every provider, in one place."""

from __future__ import annotations

import time
from collections.abc import Callable

from agents_common.llm.errors import ProviderBusyError
from agents_common.llm.provider import Provider, ProviderReply, ProviderRequest

MAX_WAIT_SECONDS = 60


class RetryingClient:
    """Sends a request again when the API was too busy to run it, and only then.

    The SDKs also retry timeouts, which could pay for the same request twice, so their own retries
    are off. This goes around `PacedClient`, so that a retry counts against the quota as well.
    """

    def __init__(
        self,
        provider: Provider,
        max_attempts: int = 5,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._provider = provider
        self._max_attempts = max_attempts
        self._sleep = sleep

    def send(self, request: ProviderRequest) -> ProviderReply:
        for attempt in range(1, self._max_attempts):
            try:
                return self._provider.send(request)
            except ProviderBusyError as error:
                self._sleep(min(max(error.retry_after, 2**attempt), MAX_WAIT_SECONDS))
        return self._provider.send(request)
