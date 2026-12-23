"""Rules that hold for the whole package."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from prospector.config import SourcesConfig, load_config
from prospector.db.models import Candidate
from prospector.resolve.match import (
    compare,
    franchise_match,
    hosts_many_businesses,
    make_record,
)
from prospector.status import TRANSITIONS, InvalidTransitionError, transition
from prospector.steps.priority import QueueItem, gate_questions, investigation_order, open_questions

ROOT = Path(__file__).parents[1]
CONFIG = load_config("v1", ROOT / "config")
FIXTURE = load_config("diners", Path(__file__).parent / "fixtures" / "config")


def test_no_sector_or_place_is_named_in_the_code() -> None:
    focus, geography = CONFIG.focus, CONFIG.geography
    names = {
        focus.name,
        geography.name,
        *geography.place_names,
        *geography.registries,
        *focus.gates,
        *focus.dimensions,
        *focus.discovery.overture_taxonomy,
        *focus.discovery.search_terms,
    }
    pattern = re.compile("|".join(rf"\b{re.escape(name)}\b" for name in names), re.IGNORECASE)
    found = [
        f"{path.relative_to(ROOT)}: {match.group(0)}"
        for path in sorted((ROOT / "src").rglob("*"))
        if path.suffix in {".py", ".md", ".j2", ".yaml"} and "registries" not in path.parts
        for match in pattern.finditer(path.read_text(encoding="utf-8"))
    ]
    assert found == []


def test_only_llm_module_imports_the_provider_client() -> None:
    sends = [
        path.name
        for path in (ROOT / "src").rglob("*.py")
        if re.search(
            r"messages\.(create|stream|parse)|anthropic\.(Async)?Anthropic", path.read_text()
        )
    ]
    assert sends == ["llm.py"]


def test_status_changes_follow_the_workflow() -> None:
    candidate = Candidate(status="discovered")
    for status in ("resolved", "queued", "investigating", "recommended", "decided"):
        transition(candidate, status)
    with pytest.raises(InvalidTransitionError):
        transition(candidate, "screened_out")
    assert set().union(*TRANSITIONS.values()) <= set(TRANSITIONS)


def test_research_starts_with_gates_and_skips_settled_questions() -> None:
    focus = FIXTURE.focus
    assert [question.id for question in gate_questions(focus)] == ["basics", "owners"]
    first = open_questions(focus, {}, {})
    assert [question.id for question in first] == ["basics", "queue", "format", "owners"]
    left = open_questions(
        focus, {"dine_in": "pass", "outside_money": "pass", "who_controls": "pass"}, {"pull": 2}
    )
    assert [question.id for question in left] == ["format"]


def test_investigation_order_keeps_an_exploration_sample() -> None:
    items = [QueueItem(str(n), f"n{n:02}", "high" if n < 9 else "low", 1) for n in range(20)]
    order = investigation_order(items, 5, 0.2, seed=1)
    assert order == investigation_order(items, 5, 0.2, seed=1)
    assert order[:4] == ["0", "1", "2", "3"]
    assert int(order[4]) >= 9


def _match(left: tuple[str, str | None, str, str], right: tuple[str, str | None, str, str]) -> str:
    records = [
        make_record(key, name, site, [phone], address, "Town", ["sitebuilder.com"])
        for key, (name, site, phone, address) in (("a", left), ("b", right))
    ]
    return compare(records[0], records[1], 92, 80)[0]


def test_brands_are_merged_on_evidence_not_on_names() -> None:
    phone, other = "(512) 555-0100", "+1 512 555 0199"
    assert _match(("Oak", "oak.com", "", ""), ("Oak West", "www.oak.com/w", "", "")) == "same"
    assert _match(("Oak Cafe LLC", None, phone, ""), ("Oak Café", None, "5125550100", "")) == "same"
    # Two shops under one site builder are not one brand.
    assert _match(("Oak", "a.sitebuilder.com", phone, ""), ("Elm", "b.sitebuilder.com", other, "")) == "different"  # noqa: E501 # fmt: skip
    assert _match(("Oak Cafe", "oak.com", phone, ""), ("Oak Cafe", "oakcafe.com", phone, "")) == "different"  # noqa: E501 # fmt: skip
    # The same name in one town is only a reason to look closer.
    assert _match(("Oak Cafe", None, phone, ""), ("Oak Cafe", None, other, "")) == "review"


def test_listed_chains_are_recognised() -> None:
    sources: SourcesConfig = FIXTURE.sources
    assert franchise_match("Burger Barn Express - Lamar", None, sources.franchises)
    assert franchise_match("Anything", "https://www.burgerbarn.com/x", sources.franchises)
    assert franchise_match("Burger Barnyard", None, sources.franchises) is None


def test_platforms_are_told_apart_from_brands_with_many_sites() -> None:
    assert hosts_many_businesses(["oak cafe", "elm street grill", "tacos luna", "the pier"])
    assert not hosts_many_businesses(["oak cafe", "oak cafe north", "oak cafe pier", "oak bar"])
    assert not hosts_many_businesses(["oak cafe", "elm street grill"])
