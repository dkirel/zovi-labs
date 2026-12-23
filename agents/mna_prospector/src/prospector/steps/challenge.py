"""The challenger's answer format and checks."""

from __future__ import annotations

from collections.abc import Callable, Collection

from prospector.steps.grade import StrictResponse

MAX_QUESTIONS = 3
MAX_POINTS = 4


class CounterPoint(StrictResponse):
    text: str
    claim_ids: list[str]
    is_gap: bool


class KeyDependency(StrictResponse):
    text: str
    claim_ids: list[str]


class FollowUpQuestion(StrictResponse):
    ask: str
    outcome_change: str


class ChallengeResponse(StrictResponse):
    case_against: list[CounterPoint]
    key_dependency: KeyDependency
    questions: list[FollowUpQuestion]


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
