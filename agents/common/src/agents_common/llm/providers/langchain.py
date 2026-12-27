"""The client for every provider that is reached through LangChain, which is not one itself.

Everything here holds for all of them. What one API does differently goes in its `Integration`,
in a module of its own such as `gemini.py`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx
import httpx2
from langchain.chat_models import init_chat_model
from langchain_core.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
    ModelTimeoutError,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    message_to_dict,
    messages_from_dict,
)

from agents_common.llm.errors import (
    ProviderAmbiguousError,
    ProviderRejectedError,
    ProviderSetupError,
)
from agents_common.llm.provider import ORIGINAL_MESSAGE, ProviderReply, ProviderRequest, Usage

TIMEOUT_SECONDS = 600
MAX_WAIT_SECONDS = 60
LOST = "connection lost while waiting for the API"

_STOP_REASONS = {"stop": "end_turn", "tool_call": "tool_use", "length": "max_tokens"}
_SETUP_ERRORS = (ModelAuthenticationError, ModelPermissionDeniedError, ModelNotFoundError)


@dataclass(frozen=True)
class Integration:
    """How one API differs from the others."""

    # LangChain's name for the provider, as `init_chat_model` takes it.
    model_provider: str
    # The `max_retries` that makes its LangChain package send a request only once.
    max_retries: int = 0
    # Effort levels that the API lacks, and the level to use instead.
    effort_aliases: Mapping[str, str] = field(default_factory=dict)
    # Spots account problems that LangChain reports as some other kind of error, and explains them.
    setup_problem: Callable[[ModelError], str | None] = lambda error: None
    # The seconds that a "too many requests" error asks to wait.
    retry_after: Callable[[ModelError], float] = lambda error: 0


class LangChainClient:
    """Adapter for LangChain chat models."""

    def __init__(
        self,
        integration: Integration,
        api_key: str | None = None,
        *,
        max_attempts: int = 5,
        **model_options: Any,
    ) -> None:
        self._integration = integration
        self._api_key = api_key
        self._max_attempts = max_attempts
        self._model_options = model_options

    def send(self, request: ProviderRequest) -> ProviderReply:
        if not self._api_key:
            raise ProviderSetupError(f"no API key for {self._integration.model_provider} in .env")
        messages = [SystemMessage(request.system), *_to_langchain(request.messages)]
        model = self._model(request)
        if request.output_schema:
            structured = model.with_structured_output(
                request.output_schema, method="json_schema", include_raw=True
            )
            # The gateway validates the text itself, so only the raw message is needed.
            return _to_reply(self._invoke(lambda: structured.invoke(messages))["raw"])
        if request.tools:
            tools = model.bind_tools([_to_function(tool) for tool in request.tools])
            return _to_reply(self._invoke(lambda: tools.invoke(messages)))
        return _to_reply(self._invoke(lambda: model.invoke(messages)))

    def _model(self, request: ProviderRequest) -> BaseChatModel:
        options = dict(self._model_options)
        if request.effort:
            aliases = self._integration.effort_aliases
            options["reasoning_effort"] = aliases.get(request.effort, request.effort)
        try:
            return init_chat_model(
                request.model,
                model_provider=self._integration.model_provider,
                api_key=self._api_key,
                max_tokens=request.max_tokens,
                timeout=TIMEOUT_SECONDS,
                # Retrying is done here, for the reason given in `AnthropicClient`.
                max_retries=self._integration.max_retries,
                **options,
            )
        except Exception as error:
            # Nothing was sent, and the next call would fail in the same way.
            raise ProviderSetupError(f"could not open {request.model}: {error}") from error

    def _invoke(self, call: Callable[[], Any]) -> Any:
        for attempt in range(1, self._max_attempts + 1):
            try:
                return call()
            # Before the rest, because an integration's timeout can also be a `ModelAPIError`.
            except (ModelTimeoutError, ModelConnectionError) as error:
                raise ProviderAmbiguousError(LOST) from error
            except ModelError as error:
                problem = self._integration.setup_problem(error)
                if problem or isinstance(error, _SETUP_ERRORS):
                    raise ProviderSetupError(
                        problem or f"the API refused this account: {error}"
                    ) from error
                busy = isinstance(error, (ModelRateLimitError, ModelAPIError))
                if not busy or attempt == self._max_attempts:
                    raise ProviderRejectedError(f"API error: {error}") from error
                asked = self._integration.retry_after(error)
                time.sleep(min(max(asked, 2**attempt), MAX_WAIT_SECONDS))
            except (httpx.TransportError, httpx2.TransportError) as error:
                if type(error).__name__ in ("ConnectError", "ConnectTimeout"):
                    raise ProviderRejectedError("could not connect to the API") from error
                raise ProviderAmbiguousError(LOST) from error
            except Exception as error:
                raise _unclassified(error) from error
        raise AssertionError("unreachable")


def _unclassified(error: Exception) -> Exception:
    """Sort an error that the LangChain package has no class for, by its HTTP status."""
    status = _status(error) or (_status(error.__cause__) if error.__cause__ else None)
    if status == 402:
        return ProviderSetupError(f"the API refused this account: {error}")
    # A timeout (408) or a closed connection (499) does not tell whether the request ran.
    if status is not None and 400 <= status < 500 and status not in (408, 499):
        return ProviderRejectedError(f"API error {status}: {error}")
    return ProviderAmbiguousError(f"unexpected {type(error).__name__}: {error}")


def _status(error: BaseException) -> int | None:
    for name in ("status_code", "code"):
        value = getattr(error, name, None)
        if isinstance(value, int):
            return value
    return None


def _to_function(tool: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["input_schema"],
        },
    }


def _to_langchain(messages: list[dict[str, Any]]) -> list[BaseMessage]:
    converted: list[BaseMessage] = []
    tool_names: dict[str, str] = {}
    for message in messages:
        content = message["content"]
        blocks: list[dict[str, Any]] = (
            [{"type": "text", "text": content}] if isinstance(content, str) else content
        )
        text = "\n".join(block["text"] for block in blocks if block["type"] == "text")
        if message["role"] == "assistant":
            calls = [block for block in blocks if block["type"] == "tool_use"]
            tool_names |= {call["id"]: call["name"] for call in calls}
            original = next((b["message"] for b in blocks if b["type"] == ORIGINAL_MESSAGE), None)
            if original:
                converted += messages_from_dict([original])
            else:
                converted.append(
                    AIMessage(
                        text,
                        tool_calls=[
                            {"id": call["id"], "name": call["name"], "args": call["input"]}
                            for call in calls
                        ],
                    )
                )
            continue
        converted += [
            ToolMessage(
                block["content"],
                tool_call_id=block["tool_use_id"],
                name=tool_names.get(block["tool_use_id"]),
                status="error" if block.get("is_error") else "success",
            )
            for block in blocks
            if block["type"] == "tool_result"
        ]
        if text:
            converted.append(HumanMessage(text))
    return converted


def _to_reply(message: AIMessage) -> ProviderReply:
    content: list[dict[str, Any]] = []
    if message.text:
        content.append({"type": "text", "text": str(message.text)})
    if message.tool_calls:
        content += [
            {"type": "tool_use", "id": call["id"], "name": call["name"], "input": call["args"]}
            for call in message.tool_calls
        ]
        # Some APIs reject the next turn unless their tool calls come back with all that they
        # attached, such as Gemini's thought signatures. The metadata is not always plain JSON.
        kept = message.model_copy(update={"response_metadata": {}})
        content.append({"type": ORIGINAL_MESSAGE, "message": message_to_dict(kept)})
    reason = message.response_metadata.get("normalized_finish_reason", "unknown")
    if message.invalid_tool_calls:
        reason = "invalid_tool_call"
    counts = message.usage_metadata
    usage = Usage()
    if counts:
        details = counts.get("input_token_details", {})
        cache_read = details.get("cache_read") or 0
        cache_write = details.get("cache_creation") or 0
        # LangChain counts cached tokens as input tokens too.
        usage = Usage(
            input_tokens=counts["input_tokens"] - cache_read - cache_write,
            output_tokens=counts["output_tokens"],
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
        )
    return ProviderReply(content, _STOP_REASONS.get(reason, reason), usage)
