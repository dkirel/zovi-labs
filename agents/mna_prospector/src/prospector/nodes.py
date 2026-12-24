"""Graph nodes: thin steps that load state, call one module and store the result.

No node holds a database transaction open during a model call.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, joinedload

from prospector.config import Budget
from prospector.db.models import (
    Brand,
    BrandPlace,
    Brief,
    Candidate,
    Claim,
    Document,
    Run,
    Scorecard,
)
from prospector.db.results import (
    scorecard_summary,
    store_conflicts,
    store_scorecard,
    store_verdict,
)
from prospector.evidence.pack import EvidencePack, load_pack
from prospector.evidence.render import render_claims, render_conflicts
from prospector.llm.costs import CostMeter, spent_so_far
from prospector.llm.errors import BudgetExceededError, InvalidAnswerError
from prospector.llm.gateway import CallContext
from prospector.prompting import load_prompt, sections, untrusted
from prospector.services import Services
from prospector.state import ProspectorState, Stage
from prospector.status import transition
from prospector.steps.brief import BriefResponse, brief_check
from prospector.steps.challenge import ChallengeResponse, challenge_check, current_challenge
from prospector.steps.grade import GradeResponse, completeness_check, enforce_grades
from prospector.steps.priority import gate_questions, open_questions
from prospector.steps.score import ScoringRules, evaluate_candidate
from prospector.steps.verify import VerifyResponse, verify_check, verify_task
from prospector.tools import Toolbox, tool_definitions

# Turns allowed beyond the research budget, to write down what was found and finish.
WRAP_UP_TURNS = 4


class Nodes:
    """Node functions bound to their dependencies."""

    def __init__(self, services: Services) -> None:
        self._services = services
        self._config = services.config
        self._focus = services.config.focus
        self._policy = services.config.policy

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
                verdict = self._services.gateway.structured(
                    "verify",
                    verify_task(claim, profile),
                    VerifyResponse,
                    self._context(state, "verify"),
                    check=verify_check,
                )
            except InvalidAnswerError as error:
                # An unchecked claim supports nothing, but the others are still good.
                with self._services.sessions.begin() as session:
                    row = session.get_one(Claim, claim.id)
                    row.support = "unsupported"
                    row.support_note = f"not checked: {error}"[:500]
                continue
            with self._services.sessions.begin() as session:
                store_verdict(session, claim.id, verdict)
        with self._services.sessions.begin() as session:
            pack = self._pack(session, self._brand(session, state))
            store_conflicts(session, run_id, pack.conflicts)
        return {}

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
                    "Checked claims": render_claims(pack),
                    "Conflicts": render_conflicts(pack),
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
        result = evaluate_candidate(
            ScoringRules.from_config(self._focus, self._policy.recommendation),
            {item.gate: item.result for item in gates},
            {item.dimension: item.assessment() for item in grades},
        )
        with self._services.sessions.begin() as session:
            store_scorecard(
                session,
                uuid.UUID(state["run_id"]),
                gates,
                grades,
                result,
                self._config.config_hash,
            )
        return {
            "gates": {item.gate: item.result for item in gates},
            "grades": {item.dimension: item.grade for item in grades},
            "outcome": result.outcome,
        }

    def challenge(self, state: ProspectorState) -> dict[str, Any]:
        with self._services.sessions() as session:
            brand = self._brand(session, state)
            pack = self._pack(session, brand)
            scorecard = scorecard_summary(session, uuid.UUID(state["run_id"]), self._focus)
        response = self._services.gateway.structured(
            "challenge",
            sections(
                {
                    "Business": untrusted(brand.name),
                    "Target": self._thesis(),
                    "Rubric": {key: item.anchors for key, item in self._focus.dimensions.items()},
                    "Provisional scorecard": scorecard,
                    "Recommendation bar": self._policy.recommendation.model_dump(),
                    "Checked claims": render_claims(pack),
                    "Conflicts": render_conflicts(pack),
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
                    "Checked claims": render_claims(pack),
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
                        "challenge": current_challenge(state.get("challenge"), pack.usable),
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
