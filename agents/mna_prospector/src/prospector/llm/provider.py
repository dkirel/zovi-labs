"""The provider's side: request and reply shapes, and the Anthropic client."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

import anthropic

from prospector.llm.errors import ProviderAmbiguousError, ProviderRejectedError, ProviderSetupError

# Bad key, no payment method, no permission and unknown model.
_SETUP_STATUS = frozenset({401, 402, 403, 404})


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    web_search_requests: int = 0


@dataclass(frozen=True)
class ProviderRequest:
    """One request, in the shape the provider needs it."""

    role: str
    model: str
    prompt_version: str
    system: str
    messages: list[dict[str, Any]]
    max_tokens: int
    effort: str | None = None
    tools: list[dict[str, Any]] = field(default_factory=list)
    output_schema: dict[str, Any] | None = None


@dataclass(frozen=True)
class ProviderReply:
    content: list[dict[str, Any]]
    stop_reason: str
    usage: Usage = field(default_factory=Usage)

    def text(self) -> str:
        """The last text block, which is where structured output is returned."""
        texts = [block["text"] for block in self.content if block.get("type") == "text"]
        return texts[-1] if texts else ""

    def tool_calls(self) -> list[dict[str, Any]]:
        """Tool calls that are safe to run. Any other stop reason can leave one half-written."""
        if self.stop_reason != "tool_use":
            return []
        return [block for block in self.content if block.get("type") == "tool_use"]


class Provider(Protocol):
    """The seam that tests replace with an offline fake."""

    def send(self, request: ProviderRequest) -> ProviderReply: ...


class AnthropicProvider:
    """Messages API adapter."""

    def __init__(self, api_key: str | None = None, max_attempts: int = 5) -> None:
        # The SDK also retries timeouts, which could pay for the same request twice. Retrying is
        # done here instead, and only when the API has answered that it did not run the request.
        self._client = anthropic.Anthropic(api_key=api_key, max_retries=0)
        self._max_attempts = max_attempts

    def send(self, request: ProviderRequest) -> ProviderReply:
        output_config: dict[str, Any] = {}
        if request.effort:
            output_config["effort"] = request.effort
        if request.output_schema:
            output_config["format"] = {"type": "json_schema", "schema": request.output_schema}
        arguments: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "system": request.system,
            "messages": request.messages,
            "cache_control": {"type": "ephemeral"},
        }
        if output_config:
            arguments["output_config"] = output_config
        if request.tools:
            arguments["tools"] = request.tools
        message = self._create(arguments)
        usage = message.usage
        return ProviderReply(
            content=cast(list[dict[str, Any]], message.to_dict()["content"]),
            stop_reason=message.stop_reason or "unknown",
            usage=Usage(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_input_tokens or 0,
                cache_write_tokens=usage.cache_creation_input_tokens or 0,
                web_search_requests=(
                    usage.server_tool_use.web_search_requests if usage.server_tool_use else 0
                ),
            ),
        )

    def _create(self, arguments: dict[str, Any]) -> anthropic.types.Message:
        for attempt in range(1, self._max_attempts + 1):
            try:
                return self._client.messages.create(**arguments)
            except TypeError as error:
                # The SDK raises this when it finds no credentials at all.
                if "authentication" not in str(error):
                    raise
                raise ProviderSetupError(
                    "no Anthropic credentials; set ANTHROPIC_API_KEY in .env"
                ) from error
            except anthropic.APIStatusError as error:
                if error.status_code in _SETUP_STATUS or "credit balance" in error.message:
                    raise ProviderSetupError(
                        f"the Anthropic API refused this account: {error.message}"
                    ) from error
                busy = error.status_code == 429 or error.status_code >= 500
                if not busy or attempt == self._max_attempts:
                    raise ProviderRejectedError(
                        f"API error {error.status_code}: {error.message}"
                    ) from error
                time.sleep(min(2**attempt, 30))
            except anthropic.APIConnectionError as error:
                if type(error.__cause__).__name__ in ("ConnectError", "ConnectTimeout"):
                    raise ProviderRejectedError("could not connect to the API") from error
                raise ProviderAmbiguousError("connection lost while waiting for the API") from error
        raise AssertionError("unreachable")
