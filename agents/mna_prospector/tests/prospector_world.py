"""A synthetic web and a scripted model, so that whole campaigns run offline."""

# ruff: noqa: E501

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import shapely

from agents_common.db import SessionFactory, make_engine, make_session_factory
from agents_common.llm.costs import CostMeter
from agents_common.llm.provider import ProviderReply, ProviderRequest, Usage
from agents_common.web.fetch import Fetcher
from prospector.config import ResolvedConfig, load_config
from prospector.db.models import SCHEMA, Base
from prospector.llm import make_gateway
from prospector.reference import DomainUse, ReferenceData, build_reference
from prospector.services import AGENT_NAME, Services
from prospector.sources.documents import DocumentStore
from prospector.sources.overture import Region
from prospector.sources.technologies import Technology

FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE_CONFIG = FIXTURES / "config"
BASE_CONFIG = Path(__file__).parents[2] / "conf/base/mna_prospector"
REGION_BOX = (-98.0, 30.1, -97.4, 30.6)
NOW = datetime(2026, 11, 15, 12, tzinfo=UTC)
FILLER = "The room is bright and the staff are kind to everyone who walks in. " * 8


def html(title: str, body: str, published: str | None = None, head: str = "") -> str:
    meta = (
        f'<meta property="article:published_time" content="{published}T09:00:00Z">'
        if published
        else ""
    )
    return f"<html><head><title>{title}</title>{meta}{head}</head><body>{body}</body></html>"


@dataclass
class Script:
    """What the scripted investigator records about one business."""

    pages: list[str]
    # (page number from 1, question, statement, quote, claim type, source class, signal)
    claims: list[tuple[int, str, str, str, str, str, str]]
    grades: dict[str, int | None] = field(default_factory=dict)
    gates: dict[str, str] = field(default_factory=dict)


@dataclass
class FakeProvider:
    """Answers each role from scripts, and records every request it receives."""

    scripts: dict[str, Script]
    searches: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    follow_ups: list[str] = field(default_factory=list)
    overrides: dict[str, Callable[[ProviderRequest], dict[str, Any]]] = field(default_factory=dict)
    before_send: Callable[[ProviderRequest], None] | None = None
    requests: list[ProviderRequest] = field(default_factory=list)

    def send(self, request: ProviderRequest) -> ProviderReply:
        if self.before_send:
            self.before_send(request)
        self.requests.append(request)
        usage = Usage(input_tokens=1000, output_tokens=200)
        if request.role == "search":
            query = _content(request).removeprefix("Search query: ")
            hits = [{"url": url, "title": title} for url, title in self.searches.get(query, [])]
            block = {"type": "search_results", "hits": hits}
            return ProviderReply([block], "end_turn", Usage(100, 10, web_search_requests=1))
        if request.role == "investigate":
            return self._investigate(request, usage)
        respond = self.overrides.get(request.role) or getattr(self, f"_{request.role}")
        answer = respond(request)
        return ProviderReply([{"type": "text", "text": json.dumps(answer)}], "end_turn", usage)

    def roles(self) -> Counter[str]:
        return Counter(request.role for request in self.requests)

    def _script(self, request: ProviderRequest) -> Script:
        text = _content(request)
        return next(script for name, script in self.scripts.items() if name in text)

    def _investigate(self, request: ProviderRequest, usage: Usage) -> ProviderReply:
        """First fetch the pages, then record the claims for open questions, then stop."""
        script = self._script(request)
        task = _content(request)
        questions = json.loads(
            re.findall(r"## Questions, most important first\n(\{.*?\n\})", task, re.DOTALL)[0]
        )
        step = len(request.messages) // 2
        if step == 0:
            calls = [("fetch_page", {"url": url}) for url in script.pages]
        elif step == 1:
            fetched = [
                match.group(1)
                if (match := re.search(r"document_id: (d\d+)", item["content"]))
                else ""
                for item in request.messages[2]["content"]
            ]
            calls = []
            for page, question, statement, quote, kind, source, _ in script.claims:
                if question in questions:
                    calls.append(
                        (
                            "record_claim",
                            {
                                "document_id": fetched[page - 1],
                                "question_id": question,
                                "statement": statement,
                                "quote": quote,
                                "topic": "default",
                                "claim_type": kind,
                                "source_class": source,
                                "temporal_kind": "state",
                                "fact_key": None,
                                "fact_value": None,
                            },
                        )
                    )
            calls += [
                ("mark_question", {"question_id": key, "status": "answered", "note": "done"})
                for key in questions
            ]
        else:
            return ProviderReply([{"type": "text", "text": "Done."}], "end_turn", usage)
        content = [
            {"type": "tool_use", "id": f"t{step}_{index}", "name": name, "input": arguments}
            for index, (name, arguments) in enumerate(calls)
        ]
        return ProviderReply(content, "tool_use", usage)

    def _extract(self, request: ProviderRequest) -> dict[str, Any]:
        found = re.findall(r"Try (.+?) at (https?://\S+) in (\w+)\.", _content(request))
        return {
            "businesses": [
                {"name": n, "quote": f"Try {n} at {u} in {p}.", "website": u, "place": p}
                for n, u, p in found
            ]
        }

    def _screen(self, request: ProviderRequest) -> dict[str, Any]:
        quote = "We only deliver and have no dining room"
        out = quote in _content(request)
        return {
            "decision": "screen_out" if out else "keep",
            "failed_gate": "dine_in" if out else None,
            "quote": quote if out else None,
            "interest": "normal",
            "reason": "delivery only" if out else "plausible",
        }

    def _match(self, request: ProviderRequest) -> dict[str, Any]:
        return {"same_brand": False, "reason": "not enough to tell"}

    def _verify(self, request: ProviderRequest) -> dict[str, Any]:
        text = _content(request)
        for script in self.scripts.values():
            for _, _, statement, _, kind, source, signal in script.claims:
                if f"## Statement\n<untrusted>\n{statement}\n" in text:
                    return verdict(claim_type=kind, source_class=source, ownership_signal=signal)
        return verdict(support="unsupported")

    def _grade(self, request: ProviderRequest) -> dict[str, Any]:
        text = _content(request)
        script = self._script(request)
        rubric = json.loads(re.findall(r"## Rubric\n(\{.*?\n\})", text, re.DOTALL)[0])
        by_question: dict[str, list[str]] = {}
        for claim in claims_in(text):
            by_question.setdefault(claim["question_id"], []).append(claim["id"])
        every = [claim_id for ids in by_question.values() for claim_id in ids]
        return {
            "gates": [
                {
                    "id": key,
                    "result": script.gates.get(key, "unknown"),
                    "claim_ids": every if script.gates.get(key) else [],
                    "rationale": "As the claims show.",
                }
                for key in rubric["gates"]
            ],
            "dimensions": [
                {
                    "id": key,
                    "grade": script.grades.get(key),
                    "claim_ids": every if script.grades.get(key) is not None else [],
                    "rationale": "As the claims show.",
                }
                for key in rubric["dimensions"]
            ],
        }

    def _challenge(self, request: ProviderRequest) -> dict[str, Any]:
        ids = [claim["id"] for claim in claims_in(_content(request))]
        return {
            "case_against": [
                {"text": "It rests on few sources.", "claim_ids": ids[:1], "is_gap": False}
            ],
            "key_dependency": {"text": "The demand evidence.", "claim_ids": ids[:1]},
            "questions": [
                {"ask": ask, "outcome_change": "would lower the grade"} for ask in self.follow_ups
            ],
        }

    def _brief(self, request: ProviderRequest) -> dict[str, Any]:
        text = _content(request)
        gates = json.loads(re.findall(r"## Gates\n(\{.*?\n\})", text, re.DOTALL)[0])
        unknown = [key for key, result in gates.items() if result == "unknown"]
        serves = (unknown or list(gates))[0]
        cited = {"claim_ids": [claims_in(text)[0]["id"]]}
        return {
            "bottom_line": {"text": "Worth a meeting for its following.", **cited},
            "what_it_sells": {"text": "It serves food.", **cited},
            "locations": {"text": "It has one open site.", **cited},
            "why_it_fits": [{"text": "People queue for it.", **cited}],
            "technology_observed": [],
            "technology_opportunity": None,
            "why_now": [],
            "founder_questions": [
                {"text": f"Question {number}?", "serves": serves} for number in range(3)
            ],
        }


def verdict(**changes: Any) -> dict[str, Any]:
    return {
        "same_business": True,
        "support": "supported",
        "source_class": "independent",
        "claim_type": "other",
        "ownership_signal": "none",
        "narrower_statement": None,
        "note": "The text says so.",
        **changes,
    }


def claims_in(text: str) -> list[dict[str, Any]]:
    match = re.search(r"## Claims\n(\[.*?\n\])\n</untrusted>", text, re.DOTALL)
    return json.loads(match.group(1)) if match else []


def _content(request: ProviderRequest) -> str:
    return request.messages[0]["content"]


class Web:
    """Pages served through the real fetcher."""

    def __init__(self, pages: dict[str, str]) -> None:
        self.pages = pages
        self.visits: Counter[str] = Counter()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.visits[url] += 1
        if url in self.pages:
            return httpx.Response(200, html=self.pages[url])
        return httpx.Response(404, text="missing")


def make_sessions(path: Path) -> SessionFactory:
    engine = make_engine(f"sqlite:///{path}", SCHEMA)
    Base.metadata.create_all(engine.execution_options(schema_translate_map={SCHEMA: None}))
    return make_session_factory(engine)


def make_reference(config: ResolvedConfig) -> ReferenceData:
    """A square region, one chain, one site builder and one known tool."""
    return build_reference(
        Region(shapely.box(*REGION_BOX).wkb),
        [
            DomainUse(
                domain="burgerbarn.com", name="Burger Barn Express", listings=60, name_share=1
            ),
            DomainUse(domain="sitebuilder.com", name="Oak", listings=900, name_share=0.02),
        ],
        [Technology(name="Stripe", category="Payment processors", domains=["stripe.com"])],
        config.sources,
    )


def make_services(
    sessions: SessionFactory,
    provider: FakeProvider,
    web: Web,
    *,
    config: ResolvedConfig | None = None,
    reference: ReferenceData | None = None,
    max_cost: float = 50,
) -> Services:
    config = config or load_config("diners", FIXTURE_CONFIG)
    fetcher = Fetcher(
        config.sources.fetch,
        agent_name=AGENT_NAME,
        transport=httpx.MockTransport(web),
        resolver=lambda host: ["93.184.216.34"],
        sleep=lambda seconds: None,
    )
    return Services(
        config=config,
        sessions=sessions,
        gateway=make_gateway(provider, sessions, config.models, CostMeter("command", max_cost)),
        documents=DocumentStore(fetcher, sessions, config.sources.fetch.cache_days, lambda: NOW),
        reference=reference or make_reference(config),
        now=lambda: NOW,
    )


GOOD = "https://lunastacos.com/"
NEWS = "https://austinpaper.com/lunas"
OWNED = "https://chainowned.com/"
DELIVERY = "https://ghostplate.com/"
LISTICLE = "https://foodblog.com/best"


def dining_world() -> tuple[FakeProvider, Web]:
    """Four restaurants: one good, one owned by a fund, one delivery-only and one franchise."""
    pages = {
        GOOD: html(
            "Lunas Tacos",
            f"<p>Eat in our dining room on Fifth Street every day.</p><p>{FILLER}</p>",
            head='<script src="https://js.stripe.com/v3"></script>',
        ),
        NEWS: html(
            "Lunas Tacos draws a crowd",
            "<article><p>The line at Lunas Tacos runs around the block most weekends.</p>"
            f"<p>The kitchen follows the same short menu at both counters.</p><p>{FILLER[::-1]}</p>"
            "</article>",
            "2026-10-01",
        ),
        OWNED: html(
            "Chain Owned Grill",
            "<p>Eat in our dining room by the lake.</p>"
            f"<p>Big Fork Capital acquired Chain Owned Grill in 2025.</p><p>{FILLER}</p>",
        ),
        DELIVERY: html(
            "Ghost Plate", f"<p>We only deliver and have no dining room.</p><p>{FILLER}</p>"
        ),
        LISTICLE: html(
            "Best of Austin",
            f"<p>Try Lunas Tacos at {GOOD} in Austin.</p><p>Try Ghost Plate at {DELIVERY} in "
            f"Austin.</p><p>Try Chain Owned Grill at {OWNED} in Austin.</p>"
            f'<a href="{GOOD}">Lunas</a><a href="{DELIVERY}">Ghost</a><a href="{OWNED}">Grill</a>',
        ),
    }
    scripts = {
        "Lunas Tacos": Script(
            pages=[GOOD, NEWS],
            claims=[
                (1, "basics", "Customers can eat in the dining room", "Eat in our dining room on Fifth Street every day.", "operating_fact", "self_reported", "none"),
                (2, "queue", "The line runs around the block most weekends", "The line at Lunas Tacos runs around the block most weekends.", "demand_signal", "independent", "none"),
                (2, "format", "Both counters use one short menu", "The kitchen follows the same short menu at both counters.", "operating_fact", "independent", "none"),
            ],
            gates={"dine_in": "pass"},
            grades={"pull": 3, "repeatability": 2},
        ),
        "Chain Owned Grill": Script(
            pages=[OWNED],
            claims=[
                (1, "basics", "Customers can eat in the dining room", "Eat in our dining room by the lake.", "operating_fact", "self_reported", "none"),
                (1, "owners", "Big Fork Capital acquired it in 2025", "Big Fork Capital acquired Chain Owned Grill in 2025.", "acquisition_event", "self_reported", "institutional_or_parent"),
            ],
            gates={"dine_in": "pass", "outside_money": "fail", "who_controls": "fail"},
        ),
    }  # fmt: skip
    searches = {"best taqueria Austin": [(LISTICLE, "Best of Austin")]}
    return FakeProvider(scripts, searches), Web(pages)
