"""The challenger's task, answer format and checks."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from typing import Any

from agents_common.prompting import sections, untrusted
from agents_common.schemas import StrictModel
from prospector.config import FocusConfig, RecommendationPolicy
from prospector.evidence.pack import EvidencePack
from prospector.evidence.render import render_claims, render_conflicts

MAX_QUESTIONS = 3
MAX_POINTS = 4


class CounterPoint(StrictModel):
    text: str
    claim_ids: list[str]
    is_gap: bool


class KeyDependency(StrictModel):
    text: str
    claim_ids: list[str]


class FollowUpQuestion(StrictModel):
    ask: str
    outcome_change: str


class ChallengeResponse(StrictModel):
    case_against: list[CounterPoint]
    key_dependency: KeyDependency
    questions: list[FollowUpQuestion]


def challenge_task(
    name: str,
    focus: FocusConfig,
    policy: RecommendationPolicy,
    scorecard: Mapping[str, Any],
    pack: EvidencePack,
) -> str:
    return sections(
        {
            "Business": untrusted(name),
            "Target": focus.target(),
            "Rubric": {key: item.anchors for key, item in focus.dimensions.items()},
            "Provisional scorecard": scorecard,
            "Recommendation bar": policy.model_dump(),
            "Checked claims": render_claims(pack),
            "Conflicts": render_conflicts(pack),
        }
    )


def challenge_check(usable: Collection[str]) -> Callable[[ChallengeResponse], None]:
    def check(response: ChallengeResponse) -> None:
        if not 1 <= len(response.case_against) <= MAX_POINTS:
            raise ValueError(f"case_against needs 1 to {MAX_POINTS} points")
        if len(response.questions) > MAX_QUESTIONS:
            raise ValueError(f"at most {MAX_QUESTIONS} questions are allowed")
        for point in response.case_against:
            if not point.is_gap and not point.claim_ids:
                raise ValueError("a point that is not a gap must cite claims")
        cited = {c for point in response.case_against for c in point.claim_ids}
        require_known(cited | set(response.key_dependency.claim_ids), usable)

    return check


def require_known(cited: Collection[str], usable: Collection[str]) -> None:
    unknown = sorted(set(cited) - set(usable))
    if unknown:
        raise ValueError(f"these claim IDs are missing, stale or unsupported: {', '.join(unknown)}")


def current_challenge(
    challenge: dict[str, Any] | None, usable: Collection[str]
) -> dict[str, Any] | None:
    """Drop points whose claims stopped being usable after the follow-up research."""
    if not challenge:
        return None
    kept = [
        point
        for point in challenge["case_against"]
        if all(claim_id in usable for claim_id in point["claim_ids"])
    ]
    dependency = challenge["key_dependency"]
    if any(claim_id not in usable for claim_id in dependency["claim_ids"]):
        dependency = None
    return {**challenge, "case_against": kept, "key_dependency": dependency}
