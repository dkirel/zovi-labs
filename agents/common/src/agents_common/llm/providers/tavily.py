"""Web search through Tavily, whichever model provider is used."""

from __future__ import annotations

import time
from typing import Any

import httpx

from agents_common.llm.errors import (
    ProviderAmbiguousError,
    ProviderRejectedError,
    ProviderSetupError,
)
from agents_common.llm.provider import SEARCH_RESULTS, ProviderReply, ProviderRequest, Usage

URL = "https://api.tavily.com/search"
TIMEOUT_SECONDS = 60
# The number of results does not change the price.
MAX_RESULTS = 10
_BAD_KEY_STATUS = frozenset({401, 403})
# The plan's monthly credits, and the spending limit of a pay-as-you-go account.
_USED_UP_STATUS = frozenset({432, 433})


class TavilyClient:
    """Runs one search. It answers in the shared reply format, with links and no text."""

    def __init__(
        self,
        api_key: str | None = None,
        max_attempts: int = 5,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self._max_attempts = max_attempts
        self._client = httpx.Client(timeout=TIMEOUT_SECONDS, transport=transport)

    def send(self, request: ProviderRequest) -> ProviderReply:
        if not self._api_key:
            raise ProviderSetupError("no API key for web search; set TAVILY_API_KEY in .env")
        if request.search is None:
            raise ValueError("Tavily only runs web searches")
        body: dict[str, Any] = {
            "query": request.messages[0]["content"],
            "search_depth": request.search.tool_version,
            "max_results": MAX_RESULTS,
            "include_published_date": True,
        }
        if request.search.country:
            body["country"] = request.search.country
        if request.search.exclude_domains:
            body["exclude_domains"] = request.search.exclude_domains
        response = self._post(body)
        try:
            hits = [
                {
                    "url": item["url"],
                    "title": item.get("title") or "",
                    "page_age": item.get("published_date"),
                }
                for item in response.json()["results"]
                if item.get("url")
            ]
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            # The search was answered, so it was billed.
            raise ProviderAmbiguousError("Tavily sent an answer that cannot be read") from error
        return ProviderReply(
            [{"type": SEARCH_RESULTS, "hits": hits}], "end_turn", Usage(web_search_requests=1)
        )

    def _post(self, body: dict[str, Any]) -> httpx.Response:
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = self._client.post(
                    URL, json=body, headers={"Authorization": f"Bearer {self._api_key}"}
                )
            except (httpx.ConnectError, httpx.ConnectTimeout) as error:
                raise ProviderRejectedError("could not connect to Tavily") from error
            except httpx.TransportError as error:
                raise ProviderAmbiguousError("connection lost while waiting for Tavily") from error
            status = response.status_code
            if status == 200:
                return response
            if status in _BAD_KEY_STATUS:
                raise ProviderSetupError(f"Tavily refused the API key ({status})")
            if status in _USED_UP_STATUS:
                raise ProviderSetupError(
                    "Tavily's search credits are used up; wait for them to renew, or set "
                    "web_search.provider: off in the agent's settings.yaml to go on without it"
                )
            busy = status == 429 or status >= 500
            if not busy or attempt == self._max_attempts:
                raise ProviderRejectedError(f"Tavily error {status}: {response.text[:300]}")
            time.sleep(min(2**attempt, 30))
        raise AssertionError("unreachable")
