"""Evidence rules: what may support a gate or a grade."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Literal

import pytest

from prospector.config import DimensionConfig, load_config
from prospector.evidence.dedupe import Source, origin_groups
from prospector.evidence.freshness import is_stale
from prospector.evidence.pack import build_pack
from prospector.evidence.quotes import quote_problem
from prospector.evidence.types import ClaimView
from prospector.steps.brief import BriefResponse, brief_check, what_we_do_not_know
from prospector.steps.grade import (
    DimensionJudgement,
    GateJudgement,
    GateOutcome,
    enforce_dimension,
    enforce_gate,
)

CONFIG = load_config("diners", Path(__file__).parent / "fixtures" / "config")
OWNERSHIP = CONFIG.focus.gates["outside_money"]


def claim(claim_id: str = "a", **changes: Any) -> ClaimView:
    values: dict[str, Any] = {
        "id": claim_id,
        "question_id": "owners",
        "topic": "ownership",
        "claim_type": "ownership_statement",
        "statement": "A fact",
        "quote": "A fact on a page",
        "source_class": "independent",
        "ownership_signal": "independent_owner",
        "temporal_kind": "state",
        "as_of": date(2026, 6, 1),
        "origin": claim_id,
        "url": "https://news.com/a",
    }
    return ClaimView(**{**values, **changes})


def gate(result: Literal["pass", "fail", "unknown"], *claims: ClaimView) -> GateOutcome:
    pack = build_pack(list(claims))
    judgement = GateJudgement(
        id="outside_money", result=result, claim_ids=list(pack.claims), rationale=""
    )
    return enforce_gate("outside_money", OWNERSHIP, judgement, pack.claims)


@pytest.mark.parametrize(
    ("proposed", "evidence", "expected"),
    [
        ("pass", {}, "pass"),
        ("fail", {"ownership_signal": "institutional_or_parent"}, "fail"),
        # None of these says who owns the business, whatever the judge concluded.
        ("pass", {"claim_type": "role_statement"}, "unknown"),
        ("pass", {"claim_type": "officer_listing", "source_class": "government"}, "unknown"),
        ("pass", {"claim_type": "other", "ownership_signal": "none"}, "unknown"),
        ("pass", {"ownership_signal": "none"}, "unknown"),
        # Evidence for one side cannot support the other.
        ("pass", {"ownership_signal": "institutional_or_parent"}, "unknown"),
        ("pass", {"stale": True}, "unknown"),
        ("pass", {"as_of": None, "dated": False}, "unknown"),
    ],
)
def test_ownership_needs_an_explicit_current_statement(
    proposed: Literal["pass", "fail"], evidence: dict[str, Any], expected: str
) -> None:
    assert gate(proposed, claim(**evidence)).result == expected


def test_ownership_stays_unknown_without_claims_and_on_conflict() -> None:
    assert gate("pass").result == "unknown"
    other = claim("b", ownership_signal="institutional_or_parent")
    for proposed in ("pass", "fail"):
        assert gate(proposed, claim("a"), other).result == "unknown"


def test_company_statement_is_marked_as_the_only_basis() -> None:
    outcome = gate("pass", claim(source_class="self_reported"))
    assert (outcome.result, outcome.basis) == ("pass", "company statement only")


def grade(value: Literal[0, 1, 2, 3, 4], *claims: ClaimView) -> tuple[int | None, str | None]:
    dimension = DimensionConfig(
        weight=100,
        question="?",
        independent_from_grade=3,
        anchors={0: "a", 1: "b", 2: "c", 3: "d", 4: "e"},
    )
    pack = build_pack(list(claims))
    judgement = DimensionJudgement(
        id="pull", grade=value, claim_ids=[*pack.claims, "invented"], rationale=""
    )
    outcome = enforce_dimension("pull", dimension, judgement, pack.claims, 2)
    return outcome.grade, outcome.strength


def test_grades_are_limited_by_their_evidence() -> None:
    own = claim("o", source_class="self_reported", ownership_signal="none")
    press = claim("p", ownership_signal="none")
    second = claim("q", ownership_signal="none")
    copy = claim("c", ownership_signal="none", origin="p")
    undated = claim("u", ownership_signal="none", dated=False, as_of=None)

    assert grade(4) == (None, None)
    assert grade(4, own) == (2, "weak")
    assert grade(4, press) == (4, "moderate")
    assert grade(4, press, copy) == (4, "moderate")
    assert grade(4, press, second) == (4, "strong")
    assert grade(4, undated) == (2, "moderate")
    # Low grades need evidence as well, so silence never becomes a zero.
    assert grade(0) == (None, None)
    assert grade(3, claim(stale=True)) == (None, None)


def test_copies_and_pages_of_one_site_are_one_origin() -> None:
    release = " ".join(f"word{index}" for index in range(60))
    other = " ".join(f"term{index}" for index in range(60))
    groups = origin_groups(
        [
            Source("1", "wire.com", release),
            Source("2", "paper.com", f"Local news intro. {release} Contact the editor."),
            Source("3", "daily.com", other),
            Source("4", "daily.com", "Something else entirely"),
        ],
        0.85,
    )
    assert groups["1"] == groups["2"]
    assert groups["3"] == groups["4"]
    assert groups["1"] != groups["3"]


def test_quotes_must_be_on_the_page() -> None:
    page = "They\u2019re open\n  daily \u2014 walk-ins welcome."
    assert quote_problem("They're open daily - walk-ins welcome", page) is None
    assert quote_problem("They're closed daily", page) is not None
    assert quote_problem("open", page) is not None


def test_only_dated_states_go_stale() -> None:
    limits, today = {"default": 365}, date(2026, 6, 1)
    assert is_stale("state", "x", date(2024, 1, 1), limits, today)
    assert not is_stale("event", "x", date(2014, 1, 1), limits, today)
    assert not is_stale("state", "x", None, limits, today)


def test_conflicting_facts_are_settled_only_by_rule() -> None:
    fact = {"fact_key": "sites", "ownership_signal": "none"}
    old = claim("old", fact_value="2", as_of=date(2026, 1, 1), **fact)
    new = claim("new", fact_value="3", as_of=date(2026, 6, 1), **fact)
    same_day = claim("alt", fact_value="4", as_of=date(2026, 6, 1), **fact)

    assert set(build_pack([old, new]).usable) == {"new"}
    unresolved = build_pack([new, same_day])
    assert not unresolved.usable
    assert len(unresolved.disputed_conflicts()) == 1


def _brief(**changes: Any) -> BriefResponse:
    cited = {"text": "A fact.", "claim_ids": ["a"]}
    return BriefResponse.model_validate(
        {
            "bottom_line": cited,
            "what_it_sells": cited,
            "locations": cited,
            "why_it_fits": [cited],
            "technology_observed": [],
            "technology_opportunity": None,
            "why_now": [],
            "founder_questions": [{"text": "Who?", "serves": "outside_money"}] * 3,
            **changes,
        }
    )


def test_brief_needs_citations_and_asks_about_ownership_first() -> None:
    check = brief_check({"a"}, CONFIG.focus, {"dine_in": "pass"})
    check(_brief())
    question = {"text": "What?", "serves": "pull"}
    for changes in (
        {"bottom_line": {"text": "No source.", "claim_ids": []}},
        {"bottom_line": {"text": "Invented.", "claim_ids": ["zzz"]}},
        {"why_it_fits": []},
        {"founder_questions": [question] * 3},
        {"founder_questions": [question]},
    ):
        with pytest.raises(ValueError, match=r"\w"):
            check(_brief(**changes))


def test_unknowns_are_listed_by_code() -> None:
    lines = what_we_do_not_know(CONFIG.focus, [gate("unknown")], [], ["site count"])
    assert lines[0].startswith("Outside money: unknown.")
    assert lines[1] == "Sources disagree on site count"
