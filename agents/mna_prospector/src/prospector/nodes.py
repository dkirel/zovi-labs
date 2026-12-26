"""Graph nodes: thin steps that load state, call one module and store the result.

No node holds a database transaction open during a model call.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, replace
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from prospector.db.models import Brand, Brief, Claim, Document, Run, Scorecard
from prospector.db.queries import (
    brand_of_run,
    brand_places,
    cited_documents,
    next_unchecked_claim,
)
from prospector.db.results import (
    scorecard_summary,
    store_conflicts,
    store_scorecard,
    store_verdict,
)
from prospector.evidence.pack import EvidencePack, load_pack
from prospector.llm.costs import CostMeter, spent_so_far
from prospector.llm.errors import BudgetExceededError, InvalidAnswerError
from prospector.llm.gateway import CallContext
from prospector.services import Services
from prospector.state import ProspectorState, Stage
from prospector.status import transition
from prospector.steps.brief import BriefResponse, brief_check, brief_task
from prospector.steps.challenge import (
    ChallengeResponse,
    challenge_check,
    challenge_task,
    current_challenge,
)
from prospector.steps.grade import GradeResponse, completeness_check, enforce_grades, grade_task
from prospector.steps.priority import gate_questions, open_questions
from prospector.steps.research import business_profile, research_task
from prospector.steps.score import ScoringRules, evaluate_candidate
from prospector.steps.verify import VerifyResponse, verify_check, verify_task
from prospector.tools import Toolbox, tool_definitions

# Turns allowed beyond the research budget, to write down what was found and finish.
WRAP_UP_TURNS = 4


@dataclass(frozen=True)
class _Subject:
    """The business a run is about, and what is known of it so far."""

    brand: Brand
    pack: EvidencePack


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
        subject = self._subject(state)
        documents = dict(state.get("documents", {}))
        with self._services.sessions() as session:
            profile = self._profile(session, subject.brand)
            for document_id in map(str, cited_documents(session, _run_id(state))):
                if document_id not in documents.values():
                    documents[f"d{len(documents) + 1}"] = document_id
            pages = {
                alias: session.get_one(Document, uuid.UUID(document_id)).final_url
                for alias, document_id in documents.items()
            }
        task = research_task(
            profile,
            self._focus,
            questions,
            self._policy.evidence.max_age_days,
            self._policy.budgets.of_stage(stage),
            subject.pack,
            pages,
            self._services.today,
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
                    state["messages"],
                    tool_definitions(web_search=self._config.models.search_tool is not None),
                    self._research_context(state),
                )
            except BudgetExceededError as error:
                stop = _research_budget_stop(error)
            else:
                messages = [*state["messages"], {"role": "assistant", "content": reply.content}]
                if reply.tool_calls():
                    return {"messages": messages, "turns": state["turns"] + 1}
                finished = reply.stop_reason == "end_turn"
                stop = "investigator finished" if finished else f"stopped: {reply.stop_reason}"
        return _end_stage(state, stop)

    def _stop_reason(self, state: ProspectorState) -> str | None:
        budget = self._policy.budgets.of_stage(state["stage"])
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
            brand = brand_of_run(session, _run_id(state))
        toolbox = Toolbox(
            self._services,
            state,
            brand,
            self._policy.budgets.of_stage(state["stage"]),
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
                stop = _research_budget_stop(error)
                break
        update = {
            "documents": toolbox.documents,
            "questions": toolbox.questions,
            "tool_calls": toolbox.tool_calls,
            "fetches": toolbox.fetches,
            "calls_since_claim": toolbox.calls_since_claim,
        }
        if stop:
            return {**update, **_end_stage(state, stop)}
        return {**update, "messages": [*state["messages"], {"role": "user", "content": results}]}

    def verify(self, state: ProspectorState) -> dict[str, Any]:
        """Check each new claim in a separate call that never sees the investigator's work."""
        run_id = _run_id(state)
        with self._services.sessions() as session:
            brand = brand_of_run(session, run_id)
            profile = self._profile(session, brand)
        while True:
            with self._services.sessions() as session:
                claim = next_unchecked_claim(session, run_id)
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
            store_conflicts(session, run_id, self._pack(session, brand).conflicts)
        return {}

    def grade(self, state: ProspectorState) -> dict[str, Any]:
        """Call the judge with checked evidence only, then let code decide the outcome."""
        subject = self._subject(state)
        dimensions = {} if state["stage"] == "disqualifiers" else self._focus.dimensions
        response = self._services.gateway.structured(
            "grade",
            grade_task(
                subject.brand.name, self._focus, dimensions, subject.pack, self._services.today
            ),
            GradeResponse,
            self._context(state, "grade"),
            check=completeness_check(list(self._focus.gates), list(dimensions)),
        )
        gates, grades = enforce_grades(
            response,
            self._focus,
            subject.pack.claims,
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
                _run_id(state),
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
        subject = self._subject(state)
        with self._services.sessions() as session:
            scorecard = scorecard_summary(session, _run_id(state), self._focus)
        response = self._services.gateway.structured(
            "challenge",
            challenge_task(
                subject.brand.name,
                self._focus,
                self._policy.recommendation,
                scorecard,
                subject.pack,
            ),
            ChallengeResponse,
            self._context(state, "challenge"),
            check=challenge_check(subject.pack.usable),
        )
        return {"challenge": response.model_dump()}

    def brief(self, state: ProspectorState) -> dict[str, Any]:
        run_id = _run_id(state)
        subject = self._subject(state)
        usable = subject.pack.usable
        if not usable:
            return {}
        with self._services.sessions() as session:
            profile = self._profile(session, subject.brand)
        response = self._services.gateway.structured(
            "brief",
            brief_task(
                profile,
                self._focus,
                state["outcome"],
                state["gates"],
                state.get("challenge", {}),
                subject.pack,
                self._services.today,
            ),
            BriefResponse,
            self._context(state, "brief"),
            check=brief_check(usable, self._focus, state["gates"]),
        )
        with self._services.sessions.begin() as session:
            session.execute(delete(Brief).where(Brief.run_id == run_id))
            session.add(
                Brief(
                    run_id=run_id,
                    content_json={
                        **response.model_dump(),
                        "challenge": current_challenge(state.get("challenge"), usable),
                    },
                )
            )
        return {}

    def finish(self, state: ProspectorState) -> dict[str, Any]:
        with self._services.sessions.begin() as session:
            run = session.get_one(Run, _run_id(state))
            run.status = "completed"
            run.ended_at = self._services.now()
            run.stop_reason = "; ".join(
                f"{stage}: {reason}" for stage, reason in state.get("stop_reasons", {}).items()
            )
            scorecard = session.scalars(select(Scorecard).where(Scorecard.run_id == run.id)).one()
            transition(run.candidate, state["outcome"], "; ".join(scorecard.blockers) or None)
        return {}

    def _subject(self, state: ProspectorState) -> _Subject:
        with self._services.sessions() as session:
            brand = brand_of_run(session, _run_id(state))
            return _Subject(brand, self._pack(session, brand))

    def _pack(self, session: Session, brand: Brand) -> EvidencePack:
        return load_pack(session, brand.id, self._policy.evidence, self._services.today)

    def _profile(self, session: Session, brand: Brand) -> dict[str, Any]:
        return business_profile(brand, brand_places(session, brand.id))

    def _context(self, state: ProspectorState, stage: str) -> CallContext:
        run_id = _run_id(state)
        spent = spent_so_far(self._services.sessions, run_id)
        candidate = CostMeter("candidate", self._policy.budgets.candidate_total_usd, spent)
        return CallContext(run_id=run_id, stage=stage, meters=(candidate,))

    def _research_context(self, state: ProspectorState) -> CallContext:
        """Research calls also count against their stage, and are never shared between runs."""
        stage = state["stage"]
        base = self._context(state, stage)
        spent = spent_so_far(self._services.sessions, _run_id(state), stage)
        meter = CostMeter("stage", self._policy.budgets.of_stage(stage).usd, spent)
        return replace(base, meters=(meter, *base.meters), scope=f"{state['run_id']}:{stage}")


def _run_id(state: ProspectorState) -> uuid.UUID:
    return uuid.UUID(state["run_id"])


def _end_stage(state: ProspectorState, reason: str) -> dict[str, Any]:
    return {
        "stage_done": True,
        "stop_reasons": {**state["stop_reasons"], state["stage"]: reason},
    }


def _research_budget_stop(error: BudgetExceededError) -> str:
    """Running out of a stage or candidate budget ends the research, not the run."""
    if error.budget not in ("stage", "candidate"):
        raise error
    return f"{error.budget} cost budget reached"
