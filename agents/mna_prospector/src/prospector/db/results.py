"""Store and read back what a run concluded."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from prospector.config import FocusConfig
from prospector.db.models import (
    Claim,
    ClaimConflict,
    DimensionGrade,
    GateResult,
    Scorecard,
)
from prospector.db.queries import brand_of_run
from prospector.evidence.conflicts import Conflict
from prospector.evidence.pack import short_id
from prospector.evidence.types import claim_identity
from prospector.steps.grade import DimensionOutcome, GateOutcome
from prospector.steps.score import RecommendationResult
from prospector.steps.verify import VerifyResponse


@dataclass(frozen=True)
class RunResults:
    """A run's scorecard, with its gates and grades by ID."""

    card: Scorecard
    gates: dict[str, GateResult]
    grades: dict[str, DimensionGrade]


def store_verdict(session: Session, claim_id: uuid.UUID, verdict: VerifyResponse) -> None:
    """Record the verdict, and add the narrower claim that a partial one suggests."""
    support = verdict.support if verdict.same_business else "unsupported"
    row = session.get_one(Claim, claim_id)
    row.support = support
    row.support_note = verdict.note
    # The verifier's reading of the source wins over the investigator's.
    row.source_class = verdict.source_class
    row.claim_type = verdict.claim_type
    row.ownership_signal = verdict.ownership_signal
    narrower = (verdict.narrower_statement or "").strip()
    # A narrower statement is tried once, so a child is never narrowed again.
    if support != "partial" or not narrower or row.parent_id is not None:
        return
    child_id = claim_identity(row.run_id, row.document_id, narrower, row.quote)
    if session.get(Claim, child_id) is None:
        session.add(
            Claim(
                id=child_id,
                parent_id=row.id,
                statement=narrower,
                # The old value may be part of what the quote does not support.
                value_json=None,
                **{
                    name: getattr(row, name)
                    for name in (
                        "brand_id",
                        "run_id",
                        "question_id",
                        "topic",
                        "claim_type",
                        "quote",
                        "document_id",
                        "source_class",
                        "temporal_kind",
                        "as_of",
                    )
                },
            )
        )


def store_conflicts(session: Session, run_id: uuid.UUID, conflicts: Sequence[Conflict]) -> None:
    session.execute(delete(ClaimConflict).where(ClaimConflict.run_id == run_id))
    brand_id = brand_of_run(session, run_id).id
    ids = {
        short_id(claim_id): claim_id
        for claim_id in session.scalars(select(Claim.id).where(Claim.brand_id == brand_id))
    }
    session.add_all(
        ClaimConflict(
            run_id=run_id,
            claim_a_id=ids[conflict.claim_a],
            claim_b_id=ids[conflict.claim_b],
            resolution=conflict.resolution,
            winning_claim_id=ids[conflict.winner] if conflict.winner else None,
            reason=conflict.reason,
        )
        for conflict in conflicts
    )


def store_scorecard(
    session: Session,
    run_id: uuid.UUID,
    gates: Sequence[GateOutcome],
    grades: Sequence[DimensionOutcome],
    result: RecommendationResult,
    config_hash: str,
) -> None:
    """Replace the run's results, because each stage evaluates it again."""
    for table in (GateResult, DimensionGrade, Scorecard):
        session.execute(delete(table).where(table.run_id == run_id))
    session.add_all(GateResult(run_id=run_id, **item.model_dump()) for item in gates)
    session.add_all(DimensionGrade(run_id=run_id, **item.model_dump()) for item in grades)
    session.add(
        Scorecard(
            run_id=run_id,
            recommended=result.outcome == "recommended",
            config_hash=config_hash,
            **result.model_dump(),
        )
    )


def run_results(session: Session, run_id: uuid.UUID) -> RunResults:
    gates = session.scalars(select(GateResult).where(GateResult.run_id == run_id))
    grades = session.scalars(select(DimensionGrade).where(DimensionGrade.run_id == run_id))
    return RunResults(
        card=session.scalars(select(Scorecard).where(Scorecard.run_id == run_id)).one(),
        gates={row.gate: row for row in gates},
        grades={row.dimension: row for row in grades},
    )


def scorecard_summary(session: Session, run_id: uuid.UUID, focus: FocusConfig) -> dict[str, Any]:
    results = run_results(session, run_id)
    card = results.card
    return {
        "outcome": card.outcome,
        "fit_floor": card.fit_floor,
        "fit_ceiling": card.fit_ceiling,
        "coverage": card.coverage,
        "blockers": card.blockers,
        "gates": {gate: row.result for gate, row in results.gates.items()},
        "grades": {
            dimension: {
                "grade": row.grade,
                "strength": row.strength,
                "weight": focus.dimensions[dimension].weight,
            }
            for dimension, row in results.grades.items()
        },
    }
