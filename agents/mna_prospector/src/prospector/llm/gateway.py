"""Budgeted, logged and resumable model calls.

Every call goes through the same steps: price check, budget reservation, a `model_calls` row
written before the request leaves, and strict validation of the response.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, TypeVar
from uuid import UUID

import anthropic
from pydantic import BaseModel, ValidationError

from prospector.config import ModelConfig
from prospector.db.session import SessionFactory
from prospector.llm.call_log import SHORT_KEY, CallLog, request_key
from prospector.llm.costs import CostMeter, reservation, usage_cost, worst_case_cost
from prospector.llm.errors import (
    IndeterminateCallError,
    InvalidAnswerError,
    ProviderAmbiguousError,
    ProviderRejectedError,
    ProviderSetupError,
)
from prospector.llm.provider import Provider, ProviderReply, ProviderRequest
from prospector.prompting import Prompt, load_prompt
from workflows_shared.logging import get_logger

logger = get_logger(__name__)

ResponseT = TypeVar("ResponseT", bound=BaseModel)

DEFAULT_MAX_TOKENS = 8000


@dataclass(frozen=True)
class CallContext:
    """Who a call is for. `scope` limits reuse of a stored response to calls that share it."""

    run_id: UUID | None = None
    stage: str | None = None
    meters: tuple[CostMeter, ...] = ()
    scope: str = ""


@dataclass(frozen=True)
class SearchHit:
    url: str
    title: str
    page_age: str | None = None


class ModelGateway:
    """Budgeted, logged and resumable model calls."""

    def __init__(
        self,
        provider: Provider,
        session_factory: SessionFactory,
        models: ModelConfig,
        meter: CostMeter,
    ) -> None:
        self._provider = provider
        self._log = CallLog(session_factory)
        self._models = models
        self.meter = meter
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    def structured(
        self,
        role: str,
        content: str,
        response_type: type[ResponseT],
        context: CallContext,
        *,
        prompt: str | None = None,
        check: Callable[[ResponseT], None] | None = None,
    ) -> ResponseT:
        """Return a validated response, allowing one corrected retry.

        A resumed run reuses a first invalid answer. Once both are invalid, a later request
        starts afresh, because causes such as a refusal or a schema failure can pass.

        `check` raises `ValueError` for problems that a schema cannot express.
        """
        messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
        error = ""
        keys: list[str] = []
        for _ in range(2):
            reply, key = self._execute(
                self._request(
                    role,
                    load_prompt(prompt or role),
                    messages,
                    output_schema=anthropic.transform_schema(response_type),
                ),
                context,
            )
            keys.append(key)
            try:
                if reply.stop_reason != "end_turn":
                    raise ValueError(f"response stopped early: {reply.stop_reason}")
                result = response_type.model_validate_json(reply.text())
                if check:
                    check(result)
                return result
            except (ValidationError, ValueError) as problem:
                error = str(problem)[:1500]
                self._log.mark(key, "invalid", error)
                logger.warning("%s response rejected: %s", role, error.splitlines()[0])
                messages = [
                    {
                        "role": "user",
                        "content": f"{content}\n\n## A previous answer was rejected\n{error}\n"
                        "Return a complete answer that fixes this.",
                    }
                ]
        for key in keys:
            self._log.mark(key, "failed")
        raise InvalidAnswerError(f"{role} returned no valid response: {error}")

    def turn(
        self,
        role: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        context: CallContext,
        *,
        prompt: str | None = None,
    ) -> ProviderReply:
        """Send one step of a tool-using conversation."""
        source = load_prompt(prompt or role)
        rendered = Prompt(source.name, source.version, system)
        return self._execute(self._request(role, rendered, messages, tools=tools), context)[0]

    def search(self, query: str, country: str, context: CallContext) -> list[SearchHit]:
        """Run one web search and return its links. Nothing here is evidence."""
        tool = {
            "type": self._models.search_tool.version,
            "name": "web_search",
            "max_uses": 1,
            "allowed_callers": ["direct"],
            "user_location": {"type": "approximate", "country": country},
        }
        messages = [{"role": "user", "content": f"Search query: {query}"}]
        request = self._request("search", load_prompt("search"), messages, tools=[tool])
        reply, _ = self._execute(request, context)
        hits: dict[str, SearchHit] = {}
        for block in reply.content:
            results = block.get("content")
            if block.get("type") != "web_search_tool_result":
                continue
            if not isinstance(results, list):
                logger.warning("web search failed: %s", results)
                continue
            for item in results:
                if item.get("type") == "web_search_result" and item.get("url"):
                    hits.setdefault(
                        item["url"],
                        SearchHit(item["url"], item.get("title") or "", item.get("page_age")),
                    )
        return list(hits.values())

    def _request(
        self,
        role: str,
        prompt: Prompt,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
    ) -> ProviderRequest:
        try:
            model = self._models.roles[role]
        except KeyError as error:
            raise ValueError(f"config/models.yaml has no model for role {role!r}") from error
        return ProviderRequest(
            role=role,
            model=model,
            prompt_version=prompt.version,
            system=prompt.text,
            messages=messages,
            max_tokens=self._models.max_output_tokens.get(role, DEFAULT_MAX_TOKENS),
            effort=self._models.efforts.get(role),
            tools=tools or [],
            output_schema=output_schema,
        )

    def _execute(self, request: ProviderRequest, context: CallContext) -> tuple[ProviderReply, str]:
        key = request_key(request, context.scope)
        with self._key_lock(key):
            stored = self._log.reply(key)
            if stored is not None:
                return stored, key
            reserved = worst_case_cost(self._models, request)
            with reservation((self.meter, *context.meters), reserved) as settle:
                self._log.begin(key, request, context.run_id, context.stage)
                started = time.monotonic()
                try:
                    reply = self._provider.send(request)
                except (ProviderRejectedError, ProviderSetupError) as error:
                    self._log.mark(key, "failed", str(error))
                    raise
                except ProviderAmbiguousError as error:
                    settle(reserved)
                    self._log.mark(key, "indeterminate", str(error))
                    raise IndeterminateCallError(f"{error} (call {key[:SHORT_KEY]})") from error
                cost = usage_cost(self._models, request.model, reply.usage)
                settle(cost)
                latency_ms = int((time.monotonic() - started) * 1000)
                self._log.complete(key, reply, cost, latency_ms)
        return reply, key

    @contextmanager
    def _key_lock(self, key: str) -> Iterator[None]:
        with self._locks_guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            yield
