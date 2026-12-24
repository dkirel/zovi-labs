"""Tools for the investigator. None of them can change anything outside the local database."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

import anthropic
from pydantic import Field, ValidationError
from sqlalchemy import select

from prospector.config import Budget
from prospector.db.models import Brand, Claim, Document
from prospector.evidence.pack import is_company_page, short_id
from prospector.evidence.quotes import quote_problem
from prospector.evidence.render import render_page
from prospector.evidence.types import ClaimType, SourceClass, TemporalKind, claim_identity
from prospector.llm.errors import ModelCallError
from prospector.llm.gateway import CallContext
from prospector.prompting import untrusted
from prospector.schemas import StrictModel
from prospector.services import Services
from prospector.sources.fetch import FetchBlockedError, FetchFailedError
from prospector.sources.page import Page
from prospector.state import ProspectorState
from prospector.techstack import scan_report
from prospector.utils.urls import host_of, registrable_domain, url_matches

MAX_PAGE_CHARS = 18_000
MAX_LINKS_SHOWN = 40


class WebSearchInput(StrictModel):
    query: str


class FetchPageInput(StrictModel):
    url: str


class DetectTechStackInput(StrictModel):
    domain: str


class RecordClaimInput(StrictModel):
    document_id: str = Field(description="ID of the stored page, for example d3")
    question_id: str = Field(description="ID of the question this answers")
    statement: str = Field(description="One fact, no stronger than the quote")
    quote: str = Field(description="Copied word for word from the page")
    topic: str = Field(description="Freshness topic, one of the topics listed in the task")
    claim_type: ClaimType
    source_class: SourceClass
    temporal_kind: TemporalKind = Field(
        description="event: happened on a date. state: true for now and can change"
    )
    fact_key: str | None = Field(
        description="Short snake_case key, only for a fact with a single true value at a time, "
        "such as open_location_count. Reuse the same key for the same fact. Otherwise null"
    )
    fact_value: str | None = Field(description="The value for fact_key, otherwise null")


class MarkQuestionInput(StrictModel):
    question_id: str
    status: Literal["answered", "unresolvable"]
    note: str


class ToolError(Exception):
    """A problem the investigator can act on."""


class Toolbox:
    """Runs one batch of tool calls and returns the updated counters with the results."""

    def __init__(
        self,
        services: Services,
        state: ProspectorState,
        brand: Brand,
        budget: Budget,
        context: CallContext,
    ) -> None:
        self._services = services
        self._brand = brand
        self._budget = budget
        self._context = context
        self._run_id = uuid.UUID(state["run_id"])
        self.documents = dict(state["documents"])
        self.questions = {key: dict(value) for key, value in state["questions"].items()}
        self.tool_calls = state["tool_calls"]
        self.fetches = state["fetches"]
        self.calls_since_claim = state["calls_since_claim"]

    def run(self, call: dict[str, Any]) -> dict[str, Any]:
        """Execute one tool call. Problems go back to the model as error results."""
        result: dict[str, Any] = {"type": "tool_result", "tool_use_id": call["id"]}
        try:
            tool = TOOLS.get(call["name"])
            if tool is None:
                raise ToolError(f"unknown tool {call['name']}")
            arguments = tool.input_model.model_validate(call["input"])
            if tool.is_research:
                if self.tool_calls >= self._budget.tool_calls:
                    raise ToolError(
                        "research budget is used up; record any remaining claims, mark the "
                        "questions and stop"
                    )
                self.tool_calls += 1
                self.calls_since_claim += 1
            output = tool.handler(self, arguments)
            result["content"] = output if isinstance(output, str) else json.dumps(output)
        except (ToolError, ValidationError, ModelCallError) as error:
            result["content"] = str(error)
            result["is_error"] = True
        return result

    def _web_search(self, arguments: WebSearchInput) -> str:
        try:
            hits = self._services.gateway.search(
                arguments.query, self._services.config.geography.country, self._context
            )
        except ModelCallError as error:
            # A search only finds leads, so losing one must not end the run.
            raise ToolError("this search failed; try a different query or move on") from error
        blocked = self._services.config.sources.fetch.blocked_domains
        lines = [
            f"- {hit.title} | {hit.url} | {hit.page_age or 'no date'}"
            for hit in hits
            if not url_matches(hit.url, blocked)
        ]
        return untrusted("\n".join(lines) or "No results.", source="web search")

    def _fetch_page(self, arguments: FetchPageInput) -> str:
        cached = self._services.documents.cached(arguments.url)
        if cached is None:
            if self.fetches >= self._budget.fetches:
                raise ToolError("fetch budget is used up; work with the pages already stored")
            self.fetches += 1
        try:
            document = cached or self._services.documents.get(arguments.url)
        except FetchBlockedError as error:
            raise ToolError(f"blocked: {error}") from error
        except FetchFailedError as error:
            raise ToolError(f"failed: {error}") from error
        return self._show(document)

    def _show(self, document: Document) -> str:
        alias = self._alias(document.id)
        cut = len(document.text) > MAX_PAGE_CHARS
        note = " (cut to the first part of a long page)" if cut else ""
        page = render_page(
            document,
            max_chars=MAX_PAGE_CHARS,
            links_title="Links on this page",
            max_links=MAX_LINKS_SHOWN,
        )
        published = document.published_on or "unknown"
        return f"document_id: {alias}{note}\npublished: {published}\n{page}"

    def _alias(self, document_id: uuid.UUID) -> str:
        for alias, stored in self.documents.items():
            if stored == str(document_id):
                return alias
        alias = f"d{len(self.documents) + 1}"
        self.documents[alias] = str(document_id)
        return alias

    def _detect_tech_stack(self, arguments: DetectTechStackInput) -> str:
        domain = registrable_domain(arguments.domain)
        with self._services.sessions() as session:
            pages = [
                document
                for document in session.scalars(
                    select(Document).where(
                        Document.id.in_([uuid.UUID(item) for item in self.documents.values()]),
                        Document.source_type == "web",
                    )
                )
                if is_company_page(document, self._brand)
            ]
        if not pages or domain != registrable_domain(pages[0].final_url):
            raise ToolError("fetch a page from the business's own domain first")
        hosts = {host for page in pages for host in page.asset_hosts}
        hosts |= {host_of(link["url"]) for page in pages for link in page.links}
        report = scan_report(
            host_of(pages[0].final_url), len(pages), hosts, self._services.reference.tools
        )
        url = f"{pages[0].final_url}#scan"
        stored = self._services.documents.save(
            Page(url, pages[0].final_url, "Automated website scan", report, self._services.today),
            "tech_scan",
        )
        return f"document_id: {self._alias(stored.id)}\n" + untrusted(report, source="website scan")

    def _record_claim(self, arguments: RecordClaimInput) -> dict[str, Any]:
        topics = self._services.config.policy.evidence.max_age_days
        if arguments.question_id not in self.questions:
            raise ToolError(f"question_id must be one of {sorted(self.questions)}")
        if arguments.topic not in topics:
            raise ToolError(f"topic must be one of {sorted(topics)}")
        if arguments.document_id not in self.documents:
            raise ToolError(f"document_id must be one of {sorted(self.documents)}")
        if not arguments.statement.strip():
            raise ToolError("statement is empty")
        document_id = uuid.UUID(self.documents[arguments.document_id])
        with self._services.sessions.begin() as session:
            document = session.get_one(Document, document_id)
            problem = quote_problem(arguments.quote, document.text)
            if problem:
                raise ToolError(problem)
            # The same claim gets the same ID, so repeating a batch after a crash adds nothing.
            claim_id = claim_identity(
                self._run_id, document_id, arguments.statement, arguments.quote
            )
            if session.get(Claim, claim_id) is None:
                has_fact = arguments.fact_key and arguments.fact_value
                session.add(
                    Claim(
                        id=claim_id,
                        brand_id=self._brand.id,
                        run_id=self._run_id,
                        question_id=arguments.question_id,
                        topic=arguments.topic,
                        claim_type=arguments.claim_type,
                        statement=arguments.statement.strip(),
                        value_json=(
                            {"key": arguments.fact_key, "value": arguments.fact_value}
                            if has_fact
                            else None
                        ),
                        quote=arguments.quote,
                        document_id=document_id,
                        source_class=arguments.source_class,
                        temporal_kind=arguments.temporal_kind,
                        as_of=self._as_of(document),
                    )
                )
        self.calls_since_claim = 0
        return {"claim_id": short_id(claim_id), "stored": True}

    def _as_of(self, document: Document) -> date | None:
        """A scan or live company page is true as of its fetch. Anything else needs a date."""
        live = is_company_page(document, self._brand) and not document.is_post
        if document.source_type != "web" or live:
            return document.fetched_at.date()
        return document.published_on

    def _mark_question(self, arguments: MarkQuestionInput) -> dict[str, Any]:
        if arguments.question_id not in self.questions:
            raise ToolError(f"question_id must be one of {sorted(self.questions)}")
        self.questions[arguments.question_id] |= {
            "status": arguments.status,
            "note": arguments.note,
        }
        still_open = [key for key, item in self.questions.items() if item["status"] == "open"]
        return {"open_questions": still_open}


@dataclass(frozen=True)
class Tool:
    """One tool, as the model sees it and as it runs."""

    input_model: type[StrictModel]
    description: str
    handler: Callable[[Toolbox, Any], dict[str, Any] | str]
    # Research tools count against the stage's budget. Writing down what was found does not.
    is_research: bool = False


TOOLS: dict[str, Tool] = {
    "web_search": Tool(
        WebSearchInput,
        "Search the web. Returns titles and links only. A result is a lead, not evidence.",
        Toolbox._web_search,
        is_research=True,
    ),
    "fetch_page": Tool(
        FetchPageInput,
        "Fetch and store one page. Returns its document ID, text and links. Pages that forbid "
        "automated access return `blocked`; do not look for a way around that.",
        Toolbox._fetch_page,
        is_research=True,
    ),
    "detect_tech_stack": Tool(
        DetectTechStackInput,
        "Scan the stored pages of the business's own domain for known software tools. Returns a "
        "document that claims can quote. Fetch at least the home page first.",
        Toolbox._detect_tech_stack,
        is_research=True,
    ),
    "record_claim": Tool(
        RecordClaimInput,
        "Store one fact with the exact quote that supports it. Rejected if the quote is not in "
        "the stored page.",
        Toolbox._record_claim,
    ),
    "mark_question": Tool(
        MarkQuestionInput,
        "Close a question as answered or unresolvable, with a one-sentence note.",
        Toolbox._mark_question,
    ),
}


def tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "description": tool.description,
            "strict": True,
            "input_schema": anthropic.transform_schema(tool.input_model),
        }
        for name, tool in TOOLS.items()
    ]
