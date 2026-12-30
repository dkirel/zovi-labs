"""Langfuse tracing of what is sent to a provider and what comes back.

Traces hold whole prompts. An agent decides what may be traced by choosing which providers
to wrap in `TracedProvider`. So far only live tests do, see `agents_common.testing`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from langfuse import Langfuse, LangfuseSpan

from agents_common.llm.config import ModelConfig
from agents_common.llm.costs import usage_cost
from agents_common.llm.provider import ORIGINAL_MESSAGE, Provider, ProviderReply, ProviderRequest
from workflows_shared.settings import Settings


def open_langfuse(settings: Settings, environment: str) -> Langfuse | None:
    """Connect to Langfuse, or return None if it has no keys.

    Keys that do not work are an error. The SDK would only log it, and the traces would be lost.
    """
    public = settings.langfuse_public_key
    secret = settings.langfuse_secret_key.get_secret_value() if settings.langfuse_secret_key else ""
    if not public and not secret:
        return None
    if not public or not secret:
        raise RuntimeError("set both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY, or neither")
    url = settings.langfuse_base_url
    client = Langfuse(public_key=public, secret_key=secret, base_url=url, environment=environment)
    try:
        client.auth_check()
    except Exception as error:
        raise RuntimeError(
            f"could not sign in to Langfuse at {url} ({type(error).__name__}). Check the "
            "LANGFUSE_ keys in .env, and that observability.langfuse_base_url is their region"
        ) from error
    return client


class TracedProvider:
    """Records each request to another provider as a Langfuse generation."""

    def __init__(self, provider: Provider, models: ModelConfig, langfuse: Langfuse) -> None:
        self._provider = provider
        self._models = models
        self._langfuse = langfuse

    def send(self, request: ProviderRequest) -> ProviderReply:
        parameters: dict[str, Any] = {"max_tokens": request.max_tokens, "effort": request.effort}
        with self._langfuse.start_as_current_observation(
            name=request.role,
            as_type="generation",
            model=request.model,
            model_parameters={k: v for k, v in parameters.items() if v is not None},
            input=_input(request),
            metadata={"prompt_version": request.prompt_version},
        ) as generation:
            try:
                reply = self._provider.send(request)
            except Exception as error:
                generation.update(level="ERROR", status_message=_describe(error))
                raise
            usage = reply.usage
            generation.update(
                output=_readable(reply.content),
                metadata={
                    "stop_reason": reply.stop_reason,
                    "web_search_requests": usage.web_search_requests,
                },
                usage_details={
                    "input": usage.input_tokens,
                    "output": usage.output_tokens,
                    "cache_read_input_tokens": usage.cache_read_tokens,
                    "cache_creation_input_tokens": usage.cache_write_tokens,
                },
                cost_details={"total": usage_cost(self._models, request.model, usage)},
            )
            return reply


class TraceSummary:
    """Shows a trace's first request and latest reply, or error, on its root observation.

    Langfuse takes a trace's input and output from there. Without them its list of traces is blank.
    """

    def __init__(self, root: LangfuseSpan) -> None:
        self._root = root
        self._started = False

    def of(self, provider: Provider) -> Provider:
        """Include the calls of `provider`. One trace can have several providers."""
        return _SummarizedProvider(provider, self)

    def add_request(self, request: ProviderRequest) -> None:
        if not self._started:
            self._started = True
            self._root.update(input=_input(request)["messages"])

    def add_reply(self, reply: ProviderReply) -> None:
        self._root.update(output=_readable(reply.content))

    def add_error(self, error: Exception) -> None:
        """Replace an earlier reply, which would look like the result."""
        self._root.update(output={"error": _describe(error)})


class _SummarizedProvider:
    def __init__(self, provider: Provider, summary: TraceSummary) -> None:
        self._provider = provider
        self._summary = summary

    def send(self, request: ProviderRequest) -> ProviderReply:
        self._summary.add_request(request)
        try:
            reply = self._provider.send(request)
        except Exception as error:
            self._summary.add_error(error)
            raise
        self._summary.add_reply(reply)
        return reply


def _describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def _input(request: ProviderRequest) -> dict[str, Any]:
    messages = [
        {**message, "content": _readable(message["content"])} for message in request.messages
    ]
    shown = vars(replace(request, messages=messages))
    fields = ("system", "messages", "tools", "output_schema", "search")
    return {name: shown[name] for name in fields if shown[name]}


def _readable(content: str | list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    """Leave out a provider's own copy of a message, which repeats the other blocks."""
    if isinstance(content, str):
        return content
    return [block for block in content if block.get("type") != ORIGINAL_MESSAGE]
