"""Rules that hold for the whole package."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import shapely
from prospector_world import REGION_BOX, make_reference

from prospector.config import DEFAULT_CONFIG_DIR, load_config
from prospector.db.models import Candidate
from prospector.reference import DomainUse, build_reference
from prospector.resolve.match import (
    Chain,
    ChainIndex,
    compare,
    hosts_many_businesses,
    make_record,
)
from prospector.sources.overture import Region
from prospector.status import TRANSITIONS, InvalidTransitionError, transition
from prospector.steps.priority import QueueItem, gate_questions, investigation_order, open_questions

ROOT = Path(__file__).parents[1]
CONFIG = load_config("v1", DEFAULT_CONFIG_DIR)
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


def test_only_the_provider_clients_import_a_model_library() -> None:
    library = re.compile(
        r"(import|from) (anthropic|langchain\b|langchain_core\.(messages|language_models))"
    )
    source = ROOT / "src" / "prospector"
    folders = {
        str(path.parent.relative_to(source))
        for path in source.rglob("*.py")
        if library.search(path.read_text(encoding="utf-8"))
    }
    assert folders == {"llm/providers"}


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
        make_record(key, name, site, [phone], address, "Town", {"sitebuilder.com"})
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


def test_chains_are_recognised_by_website_and_name() -> None:
    reference = make_reference(FIXTURE)

    def chain(name: str, website: str | None = None) -> bool:
        return reference.chains.find(name, website, reference.shared_hosts) is not None

    assert chain("Burger Barn Express - Lamar")
    assert chain("Burger Barn Express", "https://burgers.sitebuilder.com")
    assert chain("Anything", "https://www.burgerbarn.com/x")
    assert not chain("Burger Barnyard")
    # A location with a website of its own.
    assert chain("Burger Barn Express", "https://burgerbarn-lamar.com")
    # An independent business with its own website is not dropped for its name.
    assert not chain("Burger Barn Express", "https://otherburgers.com")


def test_a_short_chain_name_must_match_exactly() -> None:
    chains = ChainIndex([Chain("oakgrill.com", "Oak Grill", 40)])
    assert chains.find("Oak Grill", None, ())
    assert chains.find("Oak Grill Supply", None, ()) is None
    assert chains.find("Oak Grill Lamar", "oakgrill-lamar.com", (), ["Lamar"])
    assert chains.find("Oak Grill & Fitness", "oakgrillfitness.com", (), ["Lamar"]) is None
    assert chains.find("Oak Grill Lamar", None, (), ["Lamar"]) is None


def test_one_name_makes_a_chain_and_many_make_a_shared_host() -> None:
    domains = [
        DomainUse(domain="chain.com", name="Oak Grill", listings=25, name_share=0.5),
        DomainUse(domain="small.com", name="Elm Grill", listings=24, name_share=1),
        DomainUse(domain="software.com", name="Dr. Day", listings=900, name_share=0.45),
        DomainUse(domain="links.com", name="Pier", listings=10, name_share=0.1),
    ]
    region = Region(shapely.box(*REGION_BOX).wkb)
    reference = build_reference(region, domains, [], FIXTURE.sources)
    found = {
        item.domain
        for item in domains
        if reference.chains.find("x", item.domain, reference.shared_hosts)
    }
    assert found == {"chain.com"}
    assert reference.shared_hosts == {"links.com", "socialsite.example.com"}


def test_platforms_are_told_apart_from_brands_with_many_sites() -> None:
    assert hosts_many_businesses(
        "links.com", ["oak cafe", "elm street grill", "tacos luna", "the pier"]
    )
    assert not hosts_many_businesses(
        "oakcafe.com", ["oak cafe", "oak cafe north", "oak cafe pier", "oak bar"]
    )
    assert not hosts_many_businesses("links.com", ["oak cafe", "elm street grill"])


def test_a_short_brand_name_followed_by_a_location_is_one_brand() -> None:
    towns = ["sarasota", "coral gables", "winter park", "key west", "naples"]
    assert not hosts_many_businesses("pausestudio.com", [f"pause {town}" for town in towns])
    assert not hosts_many_businesses("yoga-den.com", [f"yoga den {town}" for town in towns])
    # Sharing "the" with the domain is not sharing a brand.
    assert hosts_many_businesses(
        "thelisting.com", ["the harbor grill", "the sundial", "the crooked elm", "the lark"]
    )
