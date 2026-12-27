"""Budgeted, logged and resumable model calls.

Every call goes through the same steps: price check, budget reservation, a row in the call log
written before the request leaves, and strict validation of the response.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, TypeVar
from uuid import UUID

from pydantic import BaseModel, ValidationError

from agents_common.llm.call_log import SHORT_KEY, CallLog, request_key
from agents_common.llm.config import ModelConfig
from agents_common.llm.costs import CostMeter, reservation, usage_cost, worst_case_cost
from agents_common.llm.errors import (
    IndeterminateCallError,
    InvalidAnswerError,
    ModelCallError,
    ProviderAmbiguousError,
    ProviderRejectedError,
    ProviderSetupError,
)
from agents_common.llm.provider import (
    Provider,
    ProviderReply,
    ProviderRequest,
    SearchHit,
    SearchRequest,
)
from agents_common.prompting import Prompt, PromptLibrary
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


class ModelGateway:
    """One agent's way to call models. Its prompts are named after the roles in its profile."""

    def __init__(
        self,
        provider: Provider,
        log: CallLog,
        prompts: PromptLibrary,
        models: ModelConfig,
        meter: CostMeter,
        search_provider: Provider | None = None,
    ) -> None:
        self._provider = provider
        self._search_provider = search_provider
        self.log = log
        self._prompts = prompts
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
                    self._prompts.load(role),
                    messages,
                    output_schema=response_type.model_json_schema(),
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
                self.log.mark(key, "invalid", error)
                logger.warning("%s response rejected: %s", role, error.splitlines()[0])
                messages = [
                    {
                        "role": "user",
                        "content": f"{content}\n\n## A previous answer was rejected\n{error}\n"
                        "Return a complete answer that fixes this.",
                    }
                ]
        for key in keys:
            self.log.mark(key, "failed")
        raise InvalidAnswerError(f"{role} returned no valid response: {error}")

    def turn(
        self,
        role: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        context: CallContext,
    ) -> ProviderReply:
        """Send one step of a tool-using conversation."""
        request = self._request(role, self._prompts.load(role), messages, tools=tools)
        return self._execute(request, context)[0]

    def search(
        self,
        query: str,
        country: str,
        context: CallContext,
        exclude_domains: Sequence[str] = (),
    ) -> list[SearchHit]:
        """Run one web search and return its links. Nothing here is evidence.

        Not every search tool can leave out `exclude_domains`, so results may still include them.
        """
        tool = self._models.search_tool
        if tool is None:
            raise ModelCallError("web search is off in this model profile")
        if tool.version is None:
            raise ModelCallError("the search tool has no version")
        if tool.provider is not None:
            # No model is involved, so the query is the whole request.
            request = ProviderRequest(
                role="search",
                model=tool.provider,
                prompt_version="none",
                system="",
                messages=[{"role": "user", "content": query}],
                max_tokens=0,
                search=SearchRequest(
                    tool.version, tool.country_names.get(country), list(exclude_domains)
                ),
            )
            return self._execute(request, context, self._search_provider)[0].search_hits()
        search = SearchRequest(tool.version, country)
        messages = [{"role": "user", "content": f"Search query: {query}"}]
        request = self._request("search", self._prompts.load("search"), messages, search=search)
        return self._execute(request, context)[0].search_hits()

    def _request(
        self,
        role: str,
        prompt: Prompt,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
        search: SearchRequest | None = None,
    ) -> ProviderRequest:
        try:
            model = self._models.roles[role]
        except KeyError as error:
            raise ValueError(f"the model profile has no model for role {role!r}") from error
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
            search=search,
        )

    def _execute(
        self, request: ProviderRequest, context: CallContext, provider: Provider | None = None
    ) -> tuple[ProviderReply, str]:
        """Send a request to the model provider, or to `provider` if one is given."""
        key = request_key(request, context.scope)
        with self._key_lock(key):
            stored = self.log.reply(key)
            if stored is not None:
                return stored, key
            reserved = worst_case_cost(self._models, request)
            with reservation((self.meter, *context.meters), reserved) as settle:
                self.log.begin(key, request, context.run_id, context.stage)
                started = time.monotonic()
                try:
                    reply = (provider or self._provider).send(request)
                except (ProviderRejectedError, ProviderSetupError) as error:
                    self.log.mark(key, "failed", str(error))
                    raise
                except ProviderAmbiguousError as error:
                    settle(reserved)
                    self.log.mark(key, "indeterminate", str(error))
                    raise IndeterminateCallError(f"{error} (call {key[:SHORT_KEY]})") from error
                cost = usage_cost(self._models, request.model, reply.usage)
                settle(cost)
                latency_ms = int((time.monotonic() - started) * 1000)
                self.log.complete(key, reply, cost, latency_ms)
        return reply, key

    @contextmanager
    def _key_lock(self, key: str) -> Iterator[None]:
        with self._locks_guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            yield
