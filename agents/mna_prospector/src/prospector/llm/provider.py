"""What every model provider must accept and return.

Messages, tools and replies are plain JSON in one format: the `text`, `tool_use` and `tool_result`
blocks of Anthropic's Messages API. Each client in `providers/` translates to and from it, so the
call log, the checkpoints and the workflow never depend on who answered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

# A block that keeps a provider's own message, so that the same provider can get it back unchanged.
ORIGINAL_MESSAGE = "original_message"
# A block with the links that a web search found, as `SearchHit` fields.
SEARCH_RESULTS = "search_results"


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    web_search_requests: int = 0


@dataclass(frozen=True)
class SearchRequest:
    tool_version: str
    country: str | None
    # Sites to leave out of the results. Only search providers support this.
    exclude_domains: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SearchHit:
    url: str
    title: str
    page_age: str | None = None


@dataclass(frozen=True)
class ProviderRequest:
    """One request. Messages and tools use the Messages API format, and schemas are plain JSON."""

    role: str
    model: str
    prompt_version: str
    system: str
    messages: list[dict[str, Any]]
    max_tokens: int
    effort: str | None = None
    tools: list[dict[str, Any]] = field(default_factory=list)
    output_schema: dict[str, Any] | None = None
    # Ask for one web search by the provider's own search tool. The reply then has a
    # `SEARCH_RESULTS` block.
    search: SearchRequest | None = None


@dataclass(frozen=True)
class ProviderReply:
    content: list[dict[str, Any]]
    stop_reason: str
    usage: Usage = field(default_factory=Usage)

    def text(self) -> str:
        """The last text block, which is where structured output is returned."""
        texts = [block["text"] for block in self.content if block.get("type") == "text"]
        return texts[-1] if texts else ""

    def search_hits(self) -> list[SearchHit]:
        """Links from the web search, each URL once."""
        found = [
            SearchHit(**hit)
            for block in self.content
            if block.get("type") == SEARCH_RESULTS
            for hit in block["hits"]
        ]
        return list({hit.url: hit for hit in reversed(found)}.values())[::-1]

    def tool_calls(self) -> list[dict[str, Any]]:
        """Tool calls that are safe to run. Any other stop reason can leave one half-written."""
        if self.stop_reason != "tool_use":
            return []
        return [block for block in self.content if block.get("type") == "tool_use"]


class Provider(Protocol):
    """The seam that tests replace with an offline fake."""

    def send(self, request: ProviderRequest) -> ProviderReply: ...
