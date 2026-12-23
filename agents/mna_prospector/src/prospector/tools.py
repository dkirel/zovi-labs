"""Tools for the investigator. None of them can change anything outside the local database."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from typing import Any, Literal

import anthropic
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select

from prospector.config import Budget
from prospector.db.models import Brand, Claim, Document
from prospector.evidence.pack import is_company_page, short_id
from prospector.evidence.quotes import quote_problem
from prospector.evidence.types import ClaimType, SourceClass, TemporalKind
from prospector.llm import CallContext, ModelCallError
from prospector.prompting import untrusted
from prospector.services import Services
from prospector.sources.fetch import FetchBlockedError, FetchFailedError, Page
from prospector.sources.urls import host_matches, host_of, registrable_domain
from prospector.state import ProspectorState
from prospector.techstack.detect import scan_report

MAX_PAGE_CHARS = 18_000
MAX_LINKS_SHOWN = 40
CLAIM_NAMESPACE = uuid.UUID("6b1f4f0e-3f0a-4d0e-9a55-6a4f6b6f7c11")


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WebSearchInput(ToolInput):
    query: str


class FetchPageInput(ToolInput):
    url: str


class DetectTechStackInput(ToolInput):
    domain: str


class RecordClaimInput(ToolInput):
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


class MarkQuestionInput(ToolInput):
    question_id: str
    status: Literal["answered", "unresolvable"]
    note: str


_DESCRIPTIONS: dict[str, tuple[type[ToolInput], str]] = {
    "web_search": (
        WebSearchInput,
        "Search the web. Returns titles and links only. A result is a lead, not evidence.",
    ),
    "fetch_page": (
        FetchPageInput,
        "Fetch and store one page. Returns its document ID, text and links. Pages that forbid "
        "automated access return `blocked`; do not look for a way around that.",
    ),
    "detect_tech_stack": (
        DetectTechStackInput,
        "Scan the stored pages of the business's own domain for known software tools. Returns a "
        "document that claims can quote. Fetch at least the home page first.",
    ),
    "record_claim": (
        RecordClaimInput,
        "Store one fact with the exact quote that supports it. Rejected if the quote is not in "
        "the stored page.",
    ),
    "mark_question": (
        MarkQuestionInput,
        "Close a question as answered or unresolvable, with a one-sentence note.",
    ),
}
RESEARCH_TOOLS = frozenset({"web_search", "fetch_page", "detect_tech_stack"})


def tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "description": description,
            "strict": True,
            "input_schema": anthropic.transform_schema(model),
        }
        for name, (model, description) in _DESCRIPTIONS.items()
    ]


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
        self._handlers: dict[str, Callable[[Any], dict[str, Any] | str]] = {
            "web_search": self._web_search,
            "fetch_page": self._fetch_page,
            "detect_tech_stack": self._detect_tech_stack,
            "record_claim": self._record_claim,
            "mark_question": self._mark_question,
        }

    def run(self, call: dict[str, Any]) -> dict[str, Any]:
        """Execute one tool call. Problems go back to the model as error results."""
        name = call["name"]
        result: dict[str, Any] = {"type": "tool_result", "tool_use_id": call["id"]}
        try:
            if name not in _DESCRIPTIONS:
                raise ToolError(f"unknown tool {name}")
            arguments = _DESCRIPTIONS[name][0].model_validate(call["input"])
            if name in RESEARCH_TOOLS:
                if self.tool_calls >= self._budget.tool_calls:
                    raise ToolError(
                        "research budget is used up; record any remaining claims, mark the "
                        "questions and stop"
                    )
                self.tool_calls += 1
                self.calls_since_claim += 1
            output = self._handlers[name](arguments)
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
            if not host_matches(host_of(hit.url), blocked)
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
        text = document.text[:MAX_PAGE_CHARS]
        note = " (cut to the first part of a long page)" if len(document.text) > len(text) else ""
        links = "\n".join(
            f"- {link['text']} | {link['url']}" for link in document.links[:MAX_LINKS_SHOWN]
        )
        return (
            f"document_id: {alias}{note}\n"
            f"published: {document.published_on or 'unknown'}\n"
            + untrusted(
                f"{document.title or ''}\n\n{text}\n\nLinks on this page:\n{links}",
                url=document.final_url,
            )
        )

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
        report = scan_report(host_of(pages[0].final_url), len(pages), hosts)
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

    def _as_of(self, document: Document) -> Any:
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


def claim_identity(
    run_id: uuid.UUID, document_id: uuid.UUID, statement: str, quote: str
) -> uuid.UUID:
    return uuid.uuid5(CLAIM_NAMESPACE, f"{run_id}|{document_id}|{statement.strip()}|{quote}")
