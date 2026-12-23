"""The only module that calls a model.

`ModelGateway` puts every call through the same steps: price check, budget reservation, a
`model_calls` row written before the request leaves, and strict validation of the response.
A completed call is reused when the same logical request comes round again, so a resumed run
never pays twice.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Protocol, TypeVar, cast
from uuid import UUID

import anthropic
from pydantic import BaseModel, ValidationError
from sqlalchemy import func, select

from prospector.config import ModelConfig, ModelPrice
from prospector.db.models import ModelCall
from prospector.db.session import SessionFactory
from prospector.prompting import Prompt, load_prompt
from workflows_shared.logging import get_logger

logger = get_logger(__name__)

ResponseT = TypeVar("ResponseT", bound=BaseModel)

DEFAULT_MAX_TOKENS = 8000
# Rough and deliberately high, so that budget reservations err on the safe side.
CHARS_PER_TOKEN = 3
# Search results are added to the prompt by the server, so they are not visible beforehand.
SEARCH_RESULT_TOKENS = 30_000
# Bad key, no payment method, no permission and unknown model.
_SETUP_STATUS = frozenset({401, 402, 403, 404})


class ModelCallError(RuntimeError):
    """A model call that produced no usable result."""


class InvalidAnswerError(ModelCallError):
    """The model answered, but not in a usable form, and the corrected retry failed as well."""


class ProviderRejectedError(ModelCallError):
    """The provider definitely did not run the request, so it is safe to send again."""


class ProviderSetupError(RuntimeError):
    """The key, account or model name is wrong, so every other call would fail as well.

    This is not a `ModelCallError`: steps may work around one bad call, but not around this.
    """


class ProviderAmbiguousError(ModelCallError):
    """The connection failed after the request may have been accepted and billed."""


class IndeterminateCallError(ModelCallError):
    """An earlier attempt may have been billed. An operator must allow the retry."""


class WaitingCallError(IndeterminateCallError):
    """The call was cut off earlier, and nothing was sent this time."""


class PricingError(RuntimeError):
    """A price needed for a paid run is missing or too old."""


class BudgetExceededError(RuntimeError):
    """The next call could take spending past a limit."""

    def __init__(self, budget: str) -> None:
        super().__init__(f"{budget} budget reached")
        self.budget = budget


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


class CostMeter:
    """Thread-safe spending limit. Calls reserve their worst case, then settle the real cost."""

    def __init__(self, name: str, limit_usd: float, spent_usd: float = 0.0) -> None:
        self.name = name
        self.limit_usd = limit_usd
        self.spent_usd = spent_usd
        self.exhausted = False
        self._reserved = 0.0
        self._lock = threading.Lock()

    def reserve(self, amount: float) -> None:
        with self._lock:
            if self.spent_usd + self._reserved + amount > self.limit_usd:
                self.exhausted = True
                raise BudgetExceededError(self.name)
            self._reserved += amount

    def settle(self, reserved: float, actual: float) -> None:
        with self._lock:
            self._reserved -= reserved
            self.spent_usd += actual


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


def check_pricing(models: ModelConfig, review_days: int, today: date) -> None:
    """Refuse paid work unless every price it needs is set and recent."""
    problems: list[str] = []
    for model in sorted(set(models.roles.values())):
        price = models.prices.get(model)
        rates = price and (
            price.input_usd_per_million,
            price.output_usd_per_million,
            price.cache_read_usd_per_million,
            price.cache_write_usd_per_million,
        )
        if not price or not rates or None in rates:
            problems.append(f"{model}: price is not set")
        elif price.as_of is None or (today - price.as_of).days > review_days:
            problems.append(f"{model}: price is older than {review_days} days")
    tool = models.search_tool
    if tool.version is None or tool.price_usd_per_request is None:
        problems.append("search tool: version or price is not set")
    elif tool.as_of is None or (today - tool.as_of).days > review_days:
        problems.append(f"search tool: price is older than {review_days} days")
    if problems:
        raise PricingError(
            "Check config/models.yaml against the official pricing pages. " + "; ".join(problems)
        )


def spent_so_far(session_factory: SessionFactory, run_id: UUID, stage: str | None = None) -> float:
    """Cost already recorded for a run, so that a resumed run keeps its original limits."""
    query = select(func.coalesce(func.sum(ModelCall.cost_usd), 0.0)).where(
        ModelCall.run_id == run_id
    )
    if stage is not None:
        query = query.where(ModelCall.stage == stage)
    with session_factory() as session:
        return float(session.scalars(query).one())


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
        self._sessions = session_factory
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
                self._update(key, status="invalid", error=error)
                logger.warning("%s response rejected: %s", role, error.splitlines()[0])
                messages = [
                    {
                        "role": "user",
                        "content": f"{content}\n\n## A previous answer was rejected\n{error}\n"
                        "Return a complete answer that fixes this.",
                    }
                ]
        for key in keys:
            self._update(key, status="failed")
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
            stored = self._stored_reply(key)
            if stored is not None:
                return stored, key
            price = self._price(request.model)
            reserved = self._worst_case(request, price)
            with self._reservation((self.meter, *context.meters), reserved) as settle:
                self._begin(key, request, context)
                started = time.monotonic()
                try:
                    reply = self._provider.send(request)
                except (ProviderRejectedError, ProviderSetupError) as error:
                    self._update(key, status="failed", error=str(error))
                    raise
                except ProviderAmbiguousError as error:
                    settle(reserved)
                    self._update(key, status="indeterminate", error=str(error))
                    raise IndeterminateCallError(f"{error} (call {key[:12]})") from error
                cost = self._cost(reply.usage, price)
                settle(cost)
                self._complete(
                    key,
                    reply.usage,
                    cost,
                    response_json={"content": reply.content, "stop_reason": reply.stop_reason},
                    latency_ms=int((time.monotonic() - started) * 1000),
                )
        return reply, key

    @contextmanager
    def _key_lock(self, key: str) -> Iterator[None]:
        with self._locks_guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            yield

    @contextmanager
    def _reservation(
        self, meters: Sequence[CostMeter], amount: float
    ) -> Iterator[Callable[[float], None]]:
        """Hold `amount` on every meter, and release it at the settled cost (zero by default)."""
        actual = 0.0

        def settle(cost: float) -> None:
            nonlocal actual
            actual = cost

        held: list[CostMeter] = []
        try:
            for meter in meters:
                meter.reserve(amount)
                held.append(meter)
            yield settle
        finally:
            for meter in held:
                meter.settle(amount, actual)

    def _stored_reply(self, key: str) -> ProviderReply | None:
        with self._sessions() as session:
            row = session.scalars(select(ModelCall).where(ModelCall.request_key == key)).first()
        if row is None or row.status == "failed":
            return None
        if row.response_json is not None:
            return ProviderReply(
                content=row.response_json["content"],
                stop_reason=row.response_json["stop_reason"],
                usage=Usage(
                    row.input_tokens,
                    row.output_tokens,
                    row.cache_read_tokens,
                    row.cache_write_tokens,
                    row.web_search_requests,
                ),
            )
        self._update(key, status="indeterminate")
        raise WaitingCallError(
            f"call {key[:12]} was interrupted and may have been billed; "
            "see `prospector calls` to allow a retry"
        )

    def _begin(self, key: str, request: ProviderRequest, context: CallContext) -> None:
        with self._sessions.begin() as session:
            row = session.scalars(select(ModelCall).where(ModelCall.request_key == key)).first()
            if row is None:
                row = ModelCall(request_key=key)
                session.add(row)
            row.run_id = context.run_id
            row.stage = context.stage
            row.role = request.role
            row.model = request.model
            row.prompt_version = request.prompt_version
            row.status = "pending"
            # If this attempt is cut off, an older answer must not be taken for its reply.
            row.response_json = None

    def _complete(self, key: str, usage: Usage, cost: float, **values: Any) -> None:
        """Store the reply. Cost and tokens add up, since a repeated request is paid for again."""
        with self._sessions.begin() as session:
            row = session.scalars(select(ModelCall).where(ModelCall.request_key == key)).one()
            row.status = "completed"
            row.error = None
            row.cost_usd += cost
            for name, count in asdict(usage).items():
                setattr(row, name, getattr(row, name) + count)
            for name, value in values.items():
                setattr(row, name, value)

    def _update(self, key: str, **values: Any) -> None:
        with self._sessions.begin() as session:
            row = session.scalars(select(ModelCall).where(ModelCall.request_key == key)).one()
            for name, value in values.items():
                setattr(row, name, value)

    def _price(self, model: str) -> ModelPrice:
        price = self._models.prices.get(model)
        if price is None:
            raise PricingError(f"{model}: price is not set")
        return price

    def _worst_case(self, request: ProviderRequest, price: ModelPrice) -> float:
        """Upper estimate of the cost: uncached input plus the longest allowed output."""
        body = json.dumps([request.system, request.messages, request.tools, request.output_schema])
        tokens = len(body) // CHARS_PER_TOKEN
        if price.max_prompt_tokens is not None and tokens > price.max_prompt_tokens:
            raise ModelCallError(f"{request.role} prompt is too long for {request.model}")
        searches = 1 if any(tool.get("max_uses") for tool in request.tools) else 0
        return self._cost(
            Usage(
                cache_write_tokens=tokens + searches * SEARCH_RESULT_TOKENS,
                output_tokens=request.max_tokens,
                web_search_requests=searches,
            ),
            price,
        )

    def _cost(self, usage: Usage, price: ModelPrice) -> float:
        tokens = (
            usage.input_tokens * (price.input_usd_per_million or 0)
            + usage.output_tokens * (price.output_usd_per_million or 0)
            + usage.cache_read_tokens * (price.cache_read_usd_per_million or 0)
            + usage.cache_write_tokens * (price.cache_write_usd_per_million or 0)
        )
        search_price = self._models.search_tool.price_usd_per_request or 0
        return tokens / 1_000_000 + usage.web_search_requests * search_price


def request_key(request: ProviderRequest, scope: str) -> str:
    """Identify a logical request, so that the same question is only ever paid for once."""
    body = json.dumps({**asdict(request), "scope": scope}, sort_keys=True, default=str)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()
