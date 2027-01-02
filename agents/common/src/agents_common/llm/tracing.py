"""Langfuse tracing of what is sent to a provider and what comes back.

Traces hold whole prompts. An agent decides what may be traced by choosing which providers
to wrap in `TracedProvider`. For the commands of an agent, `open_trace_session` does that and groups
the traces. For live tests, see `agents_common.testing`.
"""

from __future__ import annotations

import base64
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from langfuse import Langfuse, LangfuseSpan, propagate_attributes
from opentelemetry.exporter.otlp.proto.http import Compression
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace.export import SpanExporter

from agents_common.llm.config import ModelConfig
from agents_common.llm.costs import usage_cost
from agents_common.llm.provider import ORIGINAL_MESSAGE, Provider, ProviderReply, ProviderRequest
from agents_common.llm.redaction import RedactingExporter, secret_values
from workflows_shared.settings import Settings

# Langfuse drops a longer trace name.
MAX_TRACE_NAME = 200
SEND_TIMEOUT_SECONDS = 5


def open_langfuse(settings: Settings, environment: str) -> Langfuse | None:
    """Connect to Langfuse, or return None if it has no keys.

    Keys that do not work are an error. The SDK would only log it, and the traces would be lost.
    The secrets in `settings` are removed from everything that is sent.
    """
    public = settings.langfuse_public_key
    secret = settings.langfuse_secret_key.get_secret_value() if settings.langfuse_secret_key else ""
    if not public and not secret:
        return None
    if not public or not secret:
        raise RuntimeError("set both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY, or neither")
    url = settings.langfuse_base_url
    client = Langfuse(
        public_key=public,
        secret_key=secret,
        base_url=url,
        environment=environment,
        span_exporter=RedactingExporter(
            _langfuse_exporter(url, public, secret), secret_values(settings)
        ),
    )
    sdk_logger = logging.getLogger("langfuse")
    was_disabled = sdk_logger.disabled
    try:
        # The SDK also logs a failure, which would repeat the error below.
        sdk_logger.disabled = True
        client.auth_check()
    except Exception as error:
        raise RuntimeError(
            f"could not sign in to Langfuse at {url} ({type(error).__name__}). Check the "
            "LANGFUSE_ keys in .env, and that observability.langfuse_base_url is their region"
        ) from error
    finally:
        sdk_logger.disabled = was_disabled
    return client


def _langfuse_exporter(url: str, public_key: str, secret_key: str) -> SpanExporter:
    """What the SDK makes by itself. It has to be made here to put another exporter around it."""
    login = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
    return OTLPSpanExporter(
        endpoint=f"{url.rstrip('/')}/api/public/otel/v1/traces",
        headers={
            "Authorization": f"Basic {login}",
            "x-langfuse-public-key": public_key,
            # Shows traces right away instead of after some minutes.
            "x-langfuse-ingestion-version": "4",
        },
        timeout=SEND_TIMEOUT_SECONDS,
        compression=Compression.Gzip,
    )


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


class TraceSession:
    """Groups what one command sends in one Langfuse session, also from worker threads.

    Without `langfuse` it records nothing, so that an agent's code is the same either way.
    """

    def __init__(self, langfuse: Langfuse | None, session_id: str = "") -> None:
        self._langfuse = langfuse
        self._session_id = session_id

    def wrap(self, provider: Provider, models: ModelConfig) -> Provider:
        """Record the calls of `provider`. A call outside `trace` becomes a trace of its own."""
        if self._langfuse is None:
            return provider
        return _SessionProvider(TracedProvider(provider, models, self._langfuse), self._session_id)

    @contextmanager
    def trace(self, name: str, details: Any = None) -> Iterator[Callable[..., object]]:
        """Make one trace of the calls inside. Yields a function that stores the trace's result.

        Give it `error=` when the work failed without raising, so that the trace shows as an error.
        """
        if self._langfuse is None:
            yield lambda result, error=None: None
            return
        name = name[:MAX_TRACE_NAME]
        with (
            propagate_attributes(session_id=self._session_id, trace_name=name),
            self._langfuse.start_as_current_observation(name=name, input=details) as root,
        ):
            try:
                yield lambda result, error=None: root.update(
                    output=result, level="ERROR" if error else None, status_message=error
                )
            except Exception as error:
                root.update(level="ERROR", status_message=_describe(error))
                raise


NOT_TRACED = TraceSession(None)


@contextmanager
def open_trace_session(
    settings: Settings, environment: str, *, enabled: bool, tell: Callable[[str], None]
) -> Iterator[TraceSession]:
    """Trace one command, and send what is left when it ends, also after an error.

    `tell` shows the user the session's name, or that there are no keys. When not `enabled`,
    nothing connects to Langfuse.
    """
    if not enabled:
        yield NOT_TRACED
        return
    langfuse = open_langfuse(settings, environment)
    if langfuse is None:
        tell("Not traced: no Langfuse keys in .env")
        yield NOT_TRACED
        return
    session_id = f"{environment}-{datetime.now(UTC):%Y%m%d-%H%M%S}"
    tell(f"Langfuse session: {session_id}")
    try:
        yield TraceSession(langfuse, session_id)
    finally:
        langfuse.flush()


class _SessionProvider:
    def __init__(self, provider: Provider, session_id: str) -> None:
        self._provider = provider
        self._session_id = session_id

    def send(self, request: ProviderRequest) -> ProviderReply:
        # Set for each call, because a new thread does not inherit it.
        with propagate_attributes(session_id=self._session_id):
            return self._provider.send(request)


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
