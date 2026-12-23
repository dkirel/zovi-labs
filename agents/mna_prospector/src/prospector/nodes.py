"""Graph nodes: thin steps that load state, call one module and store the result.

No node holds a database transaction open during a model call.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any, Literal

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, joinedload

from prospector.config import Budget
from prospector.db.models import (
    Brand,
    BrandPlace,
    Brief,
    Candidate,
    Claim,
    ClaimConflict,
    DimensionGrade,
    Document,
    GateResult,
    Run,
    Scorecard,
)
from prospector.evidence.conflicts import Conflict
from prospector.evidence.pack import EvidencePack, load_pack, short_id
from prospector.evidence.quotes import quote_context
from prospector.evidence.types import ClaimType, OwnershipSignal, SourceClass
from prospector.llm import (
    BudgetExceededError,
    CallContext,
    CostMeter,
    InvalidAnswerError,
    spent_so_far,
)
from prospector.prompting import load_prompt, sections, untrusted
from prospector.services import Services
from prospector.state import ProspectorState, Stage
from prospector.status import transition
from prospector.steps.brief import BriefResponse, brief_check
from prospector.steps.challenge import ChallengeResponse, challenge_check
from prospector.steps.grade import (
    DimensionOutcome,
    GateOutcome,
    GradeResponse,
    StrictResponse,
    completeness_check,
    enforce_grades,
)
from prospector.steps.priority import gate_questions, open_questions
from prospector.steps.score import RecommendationResult, evaluate_candidate
from prospector.tools import Toolbox, claim_identity, tool_definitions

# Turns allowed beyond the research budget, to write down what was found and finish.
WRAP_UP_TURNS = 4


class VerifyResponse(StrictResponse):
    same_business: bool
    support: Literal["supported", "partial", "unsupported", "contradicted"]
    source_class: SourceClass
    claim_type: ClaimType
    ownership_signal: OwnershipSignal
    narrower_statement: str | None
    note: str


class Nodes:
    """Node functions bound to their dependencies."""

    def __init__(self, services: Services) -> None:
        self._services = services
        self._config = services.config
        self._focus = services.config.focus
        self._policy = services.config.policy

    # ---------------------------------------------------------------- research

    def start_disqualifiers(self, state: ProspectorState) -> dict[str, Any]:
        questions = {question.id: question.ask for question in gate_questions(self._focus)}
        return self._start_stage(state, "disqualifiers", questions)

    def start_investigation(self, state: ProspectorState) -> dict[str, Any]:
        ordered = open_questions(self._focus, state["gates"], state.get("grades", {}))
        return self._start_stage(state, "investigate", {q.id: q.ask for q in ordered})

    def start_follow_up(self, state: ProspectorState) -> dict[str, Any]:
        questions = {
            f"follow_up_{number}": question["ask"]
            for number, question in enumerate(state["challenge"]["questions"], start=1)
        }
        return self._start_stage(state, "follow_up", questions)

    def _start_stage(
        self, state: ProspectorState, stage: Stage, questions: dict[str, str]
    ) -> dict[str, Any]:
        with self._services.sessions() as session:
            brand = self._brand(session, state)
            pack = self._pack(session, brand)
            stored = [str(item) for item in dict.fromkeys(self._run_documents(session, state))]
            documents = dict(state.get("documents", {}))
            for document_id in stored:
                if document_id not in documents.values():
                    documents[f"d{len(documents) + 1}"] = document_id
            pages = {
                alias: session.get_one(Document, uuid.UUID(document_id)).final_url
                for alias, document_id in documents.items()
            }
            profile = self._profile(session, brand)
        budget: Budget = getattr(self._policy.budgets, stage)
        task = sections(
            {
                "Business": untrusted(sections({"Profile": profile}), source="business directory"),
                "Target": self._thesis(),
                "Questions, most important first": questions,
                "Freshness topics": sorted(self._policy.evidence.max_age_days),
                "Limits": f"{budget.tool_calls} searches, fetches and scans in total, of which "
                f"at most {budget.fetches} may be new page fetches.",
                "Already established": untrusted(
                    "\n".join(f"- {claim.statement}" for claim in pack.usable.values())
                    or "Nothing yet."
                ),
                "Pages already stored": pages or "None.",
                "Today": str(self._services.today),
            }
        )
        return {
            "stage": stage,
            "messages": [{"role": "user", "content": task}],
            "questions": {
                key: {"ask": ask, "status": "open", "note": ""} for key, ask in questions.items()
            },
            "documents": documents,
            "tool_calls": 0,
            "fetches": 0,
            "turns": 0,
            "calls_since_claim": 0,
            "stage_done": not questions,
            "stop_reasons": dict(state.get("stop_reasons", {})),
        }

    def agent_turn(self, state: ProspectorState) -> dict[str, Any]:
        """Ask the investigator for its next step, or end the stage."""
        stop = self._stop_reason(state)
        if stop is None:
            try:
                reply = self._services.gateway.turn(
                    "investigate",
                    load_prompt("investigate").text,
                    state["messages"],
                    tool_definitions(),
                    self._research_context(state),
                )
            except BudgetExceededError as error:
                # Running out of a stage or candidate budget ends the research, not the run.
                if error.budget not in ("stage", "candidate"):
                    raise
                stop = f"{error.budget} cost budget reached"
            else:
                messages = [*state["messages"], {"role": "assistant", "content": reply.content}]
                if reply.tool_calls():
                    return {"messages": messages, "turns": state["turns"] + 1}
                finished = reply.stop_reason == "end_turn"
                stop = "investigator finished" if finished else f"stopped: {reply.stop_reason}"
        return {
            "stage_done": True,
            "stop_reasons": {**state["stop_reasons"], state["stage"]: stop},
        }

    def _stop_reason(self, state: ProspectorState) -> str | None:
        budget: Budget = getattr(self._policy.budgets, state["stage"])
        if state["stage_done"]:
            return "no open questions"
        if all(question["status"] != "open" for question in state["questions"].values()):
            return "all questions closed"
        if state["calls_since_claim"] >= self._policy.budgets.max_calls_without_new_claim:
            return "no new claims"
        if state["turns"] >= budget.tool_calls + WRAP_UP_TURNS:
            return "turn limit reached"
        return None

    def run_tools(self, state: ProspectorState) -> dict[str, Any]:
        with self._services.sessions() as session:
            brand = self._brand(session, state)
        toolbox = Toolbox(
            self._services,
            state,
            brand,
            getattr(self._policy.budgets, state["stage"]),
            self._research_context(state),
        )
        calls = [
            block for block in state["messages"][-1]["content"] if block.get("type") == "tool_use"
        ]
        stop: str | None = None
        results = []
        for call in calls:
            try:
                results.append(toolbox.run(call))
            except BudgetExceededError as error:
                if error.budget not in ("stage", "candidate"):
                    raise
                stop = f"{error.budget} cost budget reached"
                break
        update: dict[str, Any] = {
            "documents": toolbox.documents,
            "questions": toolbox.questions,
            "tool_calls": toolbox.tool_calls,
            "fetches": toolbox.fetches,
            "calls_since_claim": toolbox.calls_since_claim,
        }
        if stop:
            update["stage_done"] = True
            update["stop_reasons"] = {**state["stop_reasons"], state["stage"]: stop}
        else:
            update["messages"] = [*state["messages"], {"role": "user", "content": results}]
        return update

    # ---------------------------------------------------------------- evaluation

    def verify(self, state: ProspectorState) -> dict[str, Any]:
        """Check each new claim in a separate call that never sees the investigator's work."""
        run_id = uuid.UUID(state["run_id"])
        while True:
            with self._services.sessions() as session:
                claim = session.scalars(
                    select(Claim)
                    .where(Claim.run_id == run_id, Claim.support == "unchecked")
                    .options(joinedload(Claim.document))
                    .order_by(Claim.created_at, Claim.id)
                    .limit(1)
                ).first()
                brand = self._brand(session, state)
                profile = self._profile(session, brand)
            if claim is None:
                break
            try:
                verdict = self._verify_claim(claim, profile, state)
            except InvalidAnswerError as error:
                # An unchecked claim supports nothing, but the others are still good.
                with self._services.sessions.begin() as session:
                    row = session.get_one(Claim, claim.id)
                    row.support = "unsupported"
                    row.support_note = f"not checked: {error}"[:500]
                continue
            self._store_verdict(claim, verdict)
        with self._services.sessions.begin() as session:
            pack = self._pack(session, self._brand(session, state))
            self._store_conflicts(session, run_id, pack.conflicts)
        return {}

    def _verify_claim(
        self, claim: Claim, profile: dict[str, Any], state: ProspectorState
    ) -> VerifyResponse:
        document = claim.document

        def check(response: VerifyResponse) -> None:
            if response.support == "partial" and not (response.narrower_statement or "").strip():
                raise ValueError("partial support needs a narrower_statement")

        content = sections(
            {
                "Business": untrusted(sections({"Profile": profile})),
                "Statement": untrusted(claim.statement),
                "Quote": untrusted(claim.quote),
                "Text around the quote": untrusted(quote_context(claim.quote, document.text)),
                "Page": untrusted(
                    f"title: {document.title or 'none'}\nurl: {document.final_url}\n"
                    f"published: {document.published_on or 'unknown'}\n"
                    f"kind: {document.source_type}"
                ),
            }
        )
        return self._services.gateway.structured(
            "verify", content, VerifyResponse, self._context(state, "verify"), check=check
        )

    def _store_verdict(self, claim: Claim, verdict: VerifyResponse) -> None:
        support = verdict.support if verdict.same_business else "unsupported"
        with self._services.sessions.begin() as session:
            row = session.get_one(Claim, claim.id)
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

    def grade(self, state: ProspectorState) -> dict[str, Any]:
        """Call the judge with checked evidence only, then let code decide the outcome."""
        gates_only = state["stage"] == "disqualifiers"
        with self._services.sessions() as session:
            brand = self._brand(session, state)
            pack = self._pack(session, brand)
            name = brand.name
        dimensions = {} if gates_only else self._focus.dimensions
        rubric = {
            "gates": {
                key: gate.model_dump(include={"kind", "question"})
                for key, gate in self._focus.gates.items()
            },
            "dimensions": {
                key: {"question": item.question, "anchors": item.anchors}
                for key, item in dimensions.items()
            },
        }
        response = self._services.gateway.structured(
            "grade",
            sections(
                {
                    "Business": untrusted(name),
                    "Target": self._thesis(),
                    "Rubric": rubric,
                    "Checked claims": _render_claims(pack),
                    "Conflicts": _render_conflicts(pack),
                    "Today": str(self._services.today),
                }
            ),
            GradeResponse,
            self._context(state, "grade"),
            check=completeness_check(list(self._focus.gates), list(dimensions)),
        )
        gates, grades = enforce_grades(
            response,
            self._focus,
            pack.claims,
            self._policy.evidence.independent_origins_for_strong,
        )
        result = self._score(gates, grades)
        with self._services.sessions.begin() as session:
            self._store_scorecard(session, uuid.UUID(state["run_id"]), gates, grades, result)
        return {
            "gates": {item.gate: item.result for item in gates},
            "grades": {item.dimension: item.grade for item in grades},
            "outcome": result.outcome,
        }

    def _score(
        self, gates: Sequence[GateOutcome], grades: Sequence[DimensionOutcome]
    ) -> RecommendationResult:
        dimensions = self._focus.dimensions
        return evaluate_candidate(
            weights={key: item.weight for key, item in dimensions.items()},
            assessments={item.dimension: item.assessment() for item in grades},
            required_dimensions={key for key, item in dimensions.items() if item.required},
            minimum_strengths={
                key: item.min_strength for key, item in dimensions.items() if item.min_strength
            },
            gates={item.gate: item.result for item in gates},
            must_pass_gates={key for key, gate in self._focus.gates.items() if gate.must_pass},
            min_coverage=self._policy.recommendation.min_coverage,
            min_fit_floor=self._policy.recommendation.min_fit_floor,
        )

    def challenge(self, state: ProspectorState) -> dict[str, Any]:
        with self._services.sessions() as session:
            brand = self._brand(session, state)
            pack = self._pack(session, brand)
            scorecard = self._scorecard_summary(session, uuid.UUID(state["run_id"]))
        response = self._services.gateway.structured(
            "challenge",
            sections(
                {
                    "Business": untrusted(brand.name),
                    "Target": self._thesis(),
                    "Rubric": {key: item.anchors for key, item in self._focus.dimensions.items()},
                    "Provisional scorecard": scorecard,
                    "Recommendation bar": self._policy.recommendation.model_dump(),
                    "Checked claims": _render_claims(pack),
                    "Conflicts": _render_conflicts(pack),
                }
            ),
            ChallengeResponse,
            self._context(state, "challenge"),
            check=challenge_check(pack.usable),
        )
        return {"challenge": response.model_dump()}

    def brief(self, state: ProspectorState) -> dict[str, Any]:
        run_id = uuid.UUID(state["run_id"])
        with self._services.sessions() as session:
            brand = self._brand(session, state)
            pack = self._pack(session, brand)
            profile = self._profile(session, brand)
        if not pack.usable:
            return {}
        response = self._services.gateway.structured(
            "brief",
            sections(
                {
                    "Business": untrusted(sections({"Profile": profile})),
                    "Target": self._thesis(),
                    "Outcome": state["outcome"],
                    "Gates": state["gates"],
                    "Dimensions": {
                        key: item.question for key, item in self._focus.dimensions.items()
                    },
                    "Case against": untrusted(sections({"Challenge": state.get("challenge", {})})),
                    "Triggers to look for": self._focus.triggers,
                    "Checked claims": _render_claims(pack),
                    "Today": str(self._services.today),
                }
            ),
            BriefResponse,
            self._context(state, "brief"),
            check=brief_check(pack.usable, self._focus, state["gates"]),
        )
        with self._services.sessions.begin() as session:
            session.execute(delete(Brief).where(Brief.run_id == run_id))
            session.add(
                Brief(
                    run_id=run_id,
                    content_json={
                        **response.model_dump(),
                        "challenge": _current_challenge(state.get("challenge"), pack),
                    },
                )
            )
        return {}

    def finish(self, state: ProspectorState) -> dict[str, Any]:
        with self._services.sessions.begin() as session:
            run = session.get_one(Run, uuid.UUID(state["run_id"]))
            run.status = "completed"
            run.ended_at = self._services.now()
            run.stop_reason = "; ".join(
                f"{stage}: {reason}" for stage, reason in state.get("stop_reasons", {}).items()
            )
            scorecard = session.scalars(select(Scorecard).where(Scorecard.run_id == run.id)).one()
            transition(run.candidate, state["outcome"], "; ".join(scorecard.blockers) or None)
        return {}

    # ---------------------------------------------------------------- helpers

    def _thesis(self) -> dict[str, Any]:
        return self._focus.model_dump(include={"thesis", "include", "exclude"})

    def _context(self, state: ProspectorState, stage: str) -> CallContext:
        run_id = uuid.UUID(state["run_id"])
        spent = spent_so_far(self._services.sessions, run_id)
        candidate = CostMeter("candidate", self._policy.budgets.candidate_total_usd, spent)
        return CallContext(run_id=run_id, stage=stage, meters=(candidate,))

    def _research_context(self, state: ProspectorState) -> CallContext:
        """Research calls also count against their stage, and are never shared between runs."""
        base = self._context(state, state["stage"])
        budget: Budget = getattr(self._policy.budgets, state["stage"])
        assert base.run_id is not None
        spent = spent_so_far(self._services.sessions, base.run_id, state["stage"])
        return CallContext(
            run_id=base.run_id,
            stage=base.stage,
            meters=(CostMeter("stage", budget.usd, spent), *base.meters),
            scope=f"{state['run_id']}:{state['stage']}",
        )

    def _brand(self, session: Session, state: ProspectorState) -> Brand:
        run = session.get_one(Run, uuid.UUID(state["run_id"]))
        return session.get_one(Brand, session.get_one(Candidate, run.candidate_id).brand_id)

    def _pack(self, session: Session, brand: Brand) -> EvidencePack:
        return load_pack(session, brand.id, self._policy.evidence, self._services.today)

    def _run_documents(self, session: Session, state: ProspectorState) -> Sequence[uuid.UUID]:
        return session.scalars(
            select(Claim.document_id)
            .where(Claim.run_id == uuid.UUID(state["run_id"]))
            .order_by(Claim.created_at, Claim.id)
        ).all()

    def _profile(self, session: Session, brand: Brand) -> dict[str, Any]:
        places = session.scalars(
            select(BrandPlace)
            .where(BrandPlace.brand_id == brand.id)
            .options(joinedload(BrandPlace.place))
        ).all()
        return {
            "name": brand.name,
            "website": brand.website,
            "listed_locations": [
                f"{item.place.name}, {item.place.address or 'no address'}, "
                f"{item.place.locality or ''}"
                for item in sorted(places, key=lambda item: item.place.overture_id)[:15]
            ],
        }

    def _store_conflicts(
        self, session: Session, run_id: uuid.UUID, conflicts: Sequence[Conflict]
    ) -> None:
        session.execute(delete(ClaimConflict).where(ClaimConflict.run_id == run_id))
        run = session.get_one(Run, run_id)
        brand_id = session.get_one(Candidate, run.candidate_id).brand_id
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

    def _store_scorecard(
        self,
        session: Session,
        run_id: uuid.UUID,
        gates: Sequence[GateOutcome],
        grades: Sequence[DimensionOutcome],
        result: RecommendationResult,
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
                config_hash=self._config.config_hash,
                **result.model_dump(),
            )
        )

    def _scorecard_summary(self, session: Session, run_id: uuid.UUID) -> dict[str, Any]:
        card = session.scalars(select(Scorecard).where(Scorecard.run_id == run_id)).one()
        gates = session.scalars(select(GateResult).where(GateResult.run_id == run_id)).all()
        grades = session.scalars(select(DimensionGrade).where(DimensionGrade.run_id == run_id))
        return {
            "outcome": card.outcome,
            "fit_floor": card.fit_floor,
            "fit_ceiling": card.fit_ceiling,
            "coverage": card.coverage,
            "blockers": card.blockers,
            "gates": {gate.gate: gate.result for gate in gates},
            "grades": {
                grade.dimension: {
                    "grade": grade.grade,
                    "strength": grade.strength,
                    "weight": self._focus.dimensions[grade.dimension].weight,
                }
                for grade in grades
            },
        }


def _render_claims(pack: EvidencePack) -> str:
    fields = {
        "id",
        "question_id",
        "claim_type",
        "statement",
        "quote",
        "source_class",
        "ownership_signal",
        "as_of",
        "origin",
        "url",
        "title",
    }
    usable = [claim.model_dump(mode="json", include=fields) for claim in pack.usable.values()]
    return untrusted(sections({"Claims": usable}) if usable else "No checked claims.")


def _render_conflicts(pack: EvidencePack) -> str:
    lines = [
        f"- {pack.claims[item.claim_a].statement} / {pack.claims[item.claim_b].statement}: "
        f"{item.reason}"
        for item in pack.disputed_conflicts()
    ]
    return untrusted("\n".join(lines) or "None.")


def _current_challenge(
    challenge: dict[str, Any] | None, pack: EvidencePack
) -> dict[str, Any] | None:
    """Drop points whose claims stopped being usable after the follow-up research."""
    if not challenge:
        return None
    usable = pack.usable
    kept = [
        point
        for point in challenge["case_against"]
        if all(claim_id in usable for claim_id in point["claim_ids"])
    ]
    dependency = challenge["key_dependency"]
    if any(claim_id not in usable for claim_id in dependency["claim_ids"]):
        dependency = None
    return {**challenge, "case_against": kept, "key_dependency": dependency}
