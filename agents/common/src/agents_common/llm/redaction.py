"""Keeps secrets out of traces.

Prompts do not hold any, but an error message could repeat a key or a connection URL. The `mask`
options of the Langfuse SDK do not reach a span's status and events, where errors are. So
`RedactingExporter` cleans the whole span, as the last step before it is sent.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.parse import quote, unquote

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import Link, Status
from pydantic import SecretStr

from workflows_shared.settings import Settings

REDACTED = "[secret]"

# A password may hold characters that should have been escaped. Database and HTTP clients then
# disagree on where it ends, so each reading has its own pattern.
URL_PASSWORDS = (
    re.compile(r"://[^:/@]*:([^@]*)@"),
    re.compile(r"://[^:/?#]*:([^/?#]*)@"),
    re.compile(r"[?&](?:ssl)?password=([^&#]+)"),
)


def secret_values(settings: Settings) -> set[str]:
    """Every `SecretStr` setting, and the passwords inside settings that are URLs."""
    found: set[str] = set()
    for name in type(settings).model_fields:
        value = getattr(settings, name)
        if isinstance(value, SecretStr):
            found.add(value.get_secret_value())
        elif isinstance(value, str):
            for pattern in URL_PASSWORDS:
                found.update(pattern.findall(value))
    return found - {""}


def make_redactor(secrets: set[str]) -> Callable[[str], str]:
    """Replaces the secrets in a text, also where they are escaped for a URL or for JSON."""
    plain = secrets | {unquote(secret) for secret in secrets}
    forms = plain | {quote(secret, safe="") for secret in plain}
    forms |= {
        json.dumps(form, ensure_ascii=ascii)[1:-1] for form in forms for ascii in (True, False)
    }
    if not forms:
        return lambda text: text
    # The longest first, because one secret can contain another.
    pattern = re.compile("|".join(map(re.escape, sorted(forms, key=len, reverse=True))))
    return lambda text: pattern.sub(REDACTED, text)


class RedactingExporter(SpanExporter):
    """Removes secrets from all text of each span before another exporter sends it."""

    def __init__(self, exporter: SpanExporter, secrets: set[str]) -> None:
        self._exporter = exporter
        self._redact = make_redactor(secrets)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return self._exporter.export([self._clean_span(span) for span in spans])

    def shutdown(self) -> None:
        self._exporter.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._exporter.force_flush(timeout_millis)

    def _clean_span(self, span: ReadableSpan) -> ReadableSpan:
        status = span.status
        if status.description:
            status = Status(status.status_code, self._redact(status.description))
        return ReadableSpan(
            name=self._redact(span.name),
            context=span.context,
            parent=span.parent,
            resource=Resource(self._clean(span.resource.attributes), span.resource.schema_url),
            attributes=self._clean(span.attributes),
            events=[
                Event(self._redact(event.name), self._clean(event.attributes), event.timestamp)
                for event in span.events
            ],
            links=[Link(link.context, self._clean(link.attributes)) for link in span.links],
            kind=span.kind,
            status=status,
            start_time=span.start_time,
            end_time=span.end_time,
            instrumentation_scope=span.instrumentation_scope,
        )

    def _clean(self, value: Any) -> Any:
        if isinstance(value, str):
            return self._redact(value)
        if isinstance(value, Mapping):
            return {self._clean(key): self._clean(item) for key, item in value.items()}
        if isinstance(value, Sequence) and not isinstance(value, bytes):
            return tuple(self._clean(item) for item in value)
        return value
