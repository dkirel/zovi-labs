"""Claude models, through the Anthropic SDK."""

from __future__ import annotations

import time
from typing import Any, cast

import anthropic

from agents_common.llm.errors import (
    ProviderAmbiguousError,
    ProviderRejectedError,
    ProviderSetupError,
)
from agents_common.llm.provider import (
    ORIGINAL_MESSAGE,
    SEARCH_RESULTS,
    ProviderReply,
    ProviderRequest,
    SearchRequest,
    Usage,
)
from workflows_shared.logging import get_logger

logger = get_logger(__name__)

# Bad key, no payment method, no permission and unknown model.
_SETUP_STATUS = frozenset({401, 402, 403, 404})


class AnthropicClient:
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
            schema = anthropic.transform_schema(request.output_schema)
            output_config["format"] = {"type": "json_schema", "schema": schema}
        arguments: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "system": request.system,
            "messages": [_without_original(message) for message in request.messages],
            "cache_control": {"type": "ephemeral"},
        }
        if output_config:
            arguments["output_config"] = output_config
        tools = [_strict_tool(tool) for tool in request.tools]
        if request.search:
            tools.append(_search_tool(request.search))
        if tools:
            arguments["tools"] = tools
        message = self._create(arguments)
        usage = message.usage
        return ProviderReply(
            content=[
                _search_results(block) if block["type"] == "web_search_tool_result" else block
                for block in cast(list[dict[str, Any]], message.to_dict()["content"])
            ],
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


def _strict_tool(tool: dict[str, Any]) -> dict[str, Any]:
    """Make the API enforce the tool's schema."""
    schema = anthropic.transform_schema(tool["input_schema"])
    return {**tool, "strict": True, "input_schema": schema}


def _search_tool(search: SearchRequest) -> dict[str, Any]:
    return {
        "type": search.tool_version,
        "name": "web_search",
        "max_uses": 1,
        "allowed_callers": ["direct"],
        "user_location": {"type": "approximate", "country": search.country},
    }


def _search_results(block: dict[str, Any]) -> dict[str, Any]:
    results = block.get("content")
    if not isinstance(results, list):
        logger.warning("web search failed: %s", results)
        results = []
    hits = [
        {"url": item["url"], "title": item.get("title") or "", "page_age": item.get("page_age")}
        for item in results
        if item.get("type") == "web_search_result" and item.get("url")
    ]
    return {"type": SEARCH_RESULTS, "hits": hits}


def _without_original(message: dict[str, Any]) -> dict[str, Any]:
    """Drop what only another provider understands, for a run that began with that provider."""
    if isinstance(message["content"], str):
        return message
    kept = [block for block in message["content"] if block.get("type") != ORIGINAL_MESSAGE]
    return {**message, "content": kept}
