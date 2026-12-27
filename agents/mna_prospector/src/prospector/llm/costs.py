"""Prices, estimates and spending limits."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import date
from uuid import UUID

from sqlalchemy import func, select

from prospector.config import ModelConfig, ModelPrice
from prospector.db.models import ModelCall
from prospector.db.session import SessionFactory
from prospector.llm.errors import BudgetExceededError, ModelCallError, PricingError
from prospector.llm.provider import ProviderRequest, Usage

# Rough and deliberately high, so that budget reservations err on the safe side.
CHARS_PER_TOKEN = 3
# Search results are added to the prompt by the server, so they are not visible beforehand.
SEARCH_RESULT_TOKENS = 30_000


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


@contextmanager
def reservation(meters: Sequence[CostMeter], amount: float) -> Iterator[Callable[[float], None]]:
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
    if tool is None:
        pass  # Web search is off, so it costs nothing.
    elif tool.version is None or tool.price_usd_per_request is None:
        problems.append("search tool: version or price is not set")
    elif tool.as_of is None or (today - tool.as_of).days > review_days:
        problems.append(f"search tool: price is older than {review_days} days")
    if problems:
        raise PricingError(
            "Check the profile in agents/conf/base/mna_prospector/models/ against the official "
            "pricing pages. " + "; ".join(problems)
        )


def price_of(models: ModelConfig, model: str) -> ModelPrice:
    price = models.prices.get(model)
    if price is None:
        raise PricingError(f"{model}: price is not set")
    return price


def usage_cost(models: ModelConfig, model: str, usage: Usage) -> float:
    search_price = (models.search_tool and models.search_tool.price_usd_per_request) or 0
    searches = usage.web_search_requests * search_price
    if _is_search_provider(models, model):
        return searches
    price = price_of(models, model)
    tokens = (
        usage.input_tokens * (price.input_usd_per_million or 0)
        + usage.output_tokens * (price.output_usd_per_million or 0)
        + usage.cache_read_tokens * (price.cache_read_usd_per_million or 0)
        + usage.cache_write_tokens * (price.cache_write_usd_per_million or 0)
    )
    return tokens / 1_000_000 + searches


def _is_search_provider(models: ModelConfig, model: str) -> bool:
    """Whether a call goes to a search provider, which charges per search and not for tokens."""
    return models.search_tool is not None and models.search_tool.provider == model


def worst_case_cost(models: ModelConfig, request: ProviderRequest) -> float:
    """Upper estimate of the cost: uncached input plus the longest allowed output."""
    if _is_search_provider(models, request.model):
        return usage_cost(models, request.model, Usage(web_search_requests=1))
    body = json.dumps([request.system, request.messages, request.tools, request.output_schema])
    tokens = len(body) // CHARS_PER_TOKEN
    longest = price_of(models, request.model).max_prompt_tokens
    if longest is not None and tokens > longest:
        raise ModelCallError(f"{request.role} prompt is too long for {request.model}")
    searches = 1 if request.search else 0
    usage = Usage(
        cache_write_tokens=tokens + searches * SEARCH_RESULT_TOKENS,
        output_tokens=request.max_tokens,
        web_search_requests=searches,
    )
    return usage_cost(models, request.model, usage)


def spent_so_far(session_factory: SessionFactory, run_id: UUID, stage: str | None = None) -> float:
    """Cost already recorded for a run, so that a resumed run keeps its original limits."""
    query = select(func.coalesce(func.sum(ModelCall.cost_usd), 0.0)).where(
        ModelCall.run_id == run_id
    )
    if stage is not None:
        query = query.where(ModelCall.stage == stage)
    with session_factory() as session:
        return float(session.scalars(query).one())
