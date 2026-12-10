from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field

from exam_prep.agents import Examiner, Explainer, Planner, Questioner, Student
from exam_prep.llm.base import LLMError
from exam_prep.logic import (
    pick_question,
    select_ticket_topics,
    target_difficulty,
    ticket_difficulties,
    topics_to_review,
)
from exam_prep.models import (
    Attempt,
    Course,
    Difficulty,
    Evaluation,
    ExamTicket,
    Explanation,
    FinalGrade,
    PlanItem,
    Question,
    StudentLevel,
    StudyPlan,
    TicketAnswer,
    TicketResult,
    Topic,
    TopicResult,
    TopicStatus,
)

if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.graph.state import CompiledStateGraph

    from exam_prep.config import Settings
    from exam_prep.llm.base import LLMClient
    from exam_prep.rag.store import QuestionBank

log = logging.getLogger(__name__)


class QueueEntry(BaseModel):
    model_config = ConfigDict(frozen=True)
    topic_id: str
    is_review: bool = False


class TopicProgress(BaseModel):
    model_config = ConfigDict(frozen=True)
    topic_id: str
    is_review: bool = False
    attempts: list[Attempt] = Field(default_factory=list)
    asked_ids: list[str] = Field(default_factory=list)


class ExamState(TypedDict, total=False):
    course: Course
    student_level: StudentLevel | None
    plan: StudyPlan
    queue: list[QueueEntry]
    current: TopicProgress | None
    pools: dict[str, list[Question]]
    notes: dict[str, list[Explanation]]
    pending_question: Question | None
    pending_answer: str | None
    results: list[TopicResult]
    consecutive_failures: int
    reviewed: list[str]
    ticket: ExamTicket | None
    ticket_answers: list[TicketAnswer]
    final: TicketResult | None


@dataclass
class ExamSystem:
    settings: Settings
    planner: Planner
    questioner: Questioner
    examiner: Examiner
    explainer: Explainer
    student: Student | None = None

    @classmethod
    def create(
        cls,
        llm: LLMClient,
        settings: Settings,
        *,
        course: Course,
        level: StudentLevel | None = None,
        bank: QuestionBank | None = None,
    ) -> ExamSystem:
        return cls(
            settings=settings,
            planner=Planner(llm),
            questioner=Questioner(
                llm,
                bank=bank if settings.rag_enabled else None,
                count=settings.questions_per_topic,
                rag_top_k=settings.rag_top_k,
            ),
            examiner=Examiner(llm),
            explainer=Explainer(llm),
            student=Student(llm, level, course=course.name) if level else None,
        )


def _targets(state: ExamState, current: TopicProgress) -> tuple[Difficulty, Difficulty | None]:
    if current.attempts:
        failed = current.attempts[-1].question.difficulty
        return target_difficulty([], retry_of=failed), failed
    history = [r.last_score for r in state.get("results", [])]
    return target_difficulty(history), None


def initial_state(course: Course, level: StudentLevel | None = None) -> ExamState:
    return {"course": course, "student_level": level}


def build_graph(  # noqa: PLR0915 - nodes are closures over the wired system
    system: ExamSystem, *, checkpointer: BaseCheckpointSaver[Any] | None = None
) -> CompiledStateGraph[ExamState, None, ExamState, ExamState]:
    s = system.settings

    def get_answer(state: ExamState, question: Question, *, phase: str, attempt: int) -> str:
        course = state["course"]
        topic = course.topic(question.topic_id)
        if system.student is not None:
            notes = state.get("notes", {}).get(topic.id, []) if phase == "training" else []
            return system.student.answer(topic, question, notes)
        value = interrupt(
            {
                "phase": phase,
                "topic": topic.title,
                "question": question.text,
                "difficulty": question.difficulty.label,
                "attempt": attempt,
            }
        )
        return str(value)

    def planner_node(state: ExamState) -> dict[str, Any]:
        plan = system.planner.make_plan(state["course"])
        return {
            "plan": plan,
            "queue": [QueueEntry(topic_id=tid) for tid in plan.study_order()],
            "current": None,
            "pools": {},
            "notes": {},
            "results": [],
            "consecutive_failures": 0,
            "reviewed": [],
            "ticket": None,
            "ticket_answers": [],
            "final": None,
        }

    def next_topic(state: ExamState) -> dict[str, Any]:
        queue = list(state.get("queue", []))
        if not queue:
            return {"current": None}
        entry = queue.pop(0)
        asked_before = [
            a.question.id
            for r in state.get("results", [])
            if r.topic_id == entry.topic_id
            for a in r.attempts
        ]
        return {
            "queue": queue,
            "current": TopicProgress(
                topic_id=entry.topic_id, is_review=entry.is_review, asked_ids=asked_before
            ),
        }

    def questioner_node(state: ExamState) -> dict[str, Any]:
        current = state["current"]
        assert current is not None
        pools = dict(state.get("pools", {}))
        pool = pools.get(current.topic_id, [])
        target, cap = _targets(state, current)
        if pick_question(pool, current.asked_ids, target, max_difficulty=cap) is not None:
            return {}
        topic = state["course"].topic(current.topic_id)
        fresh = system.questioner.generate(topic, avoid=[q.text for q in pool])
        pools[current.topic_id] = [*pool, *fresh]
        return {"pools": pools}

    def examiner_ask(state: ExamState) -> dict[str, Any]:
        current = state["current"]
        assert current is not None
        target, cap = _targets(state, current)
        pool = state["pools"][current.topic_id]
        question = system.examiner.ask(pool, current.asked_ids, target, max_difficulty=cap)
        if question is None:
            log.info("no question at or below %s for %s", cap, current.topic_id)
            question = system.examiner.ask(pool, current.asked_ids, target)
        if question is None and current.asked_ids:
            # the model keeps repeating itself: re-ask an earlier question, not the last one
            log.warning("no fresh questions for %s, re-asking an earlier one", current.topic_id)
            question = system.examiner.ask(pool, current.asked_ids[-1:], target)
        if question is None:
            raise LLMError(f"модель не дала ни одного вопроса по теме {current.topic_id}")
        return {
            "pending_question": question,
            "pending_answer": None,
            "current": current.model_copy(update={"asked_ids": [*current.asked_ids, question.id]}),
        }

    def answer_node(state: ExamState) -> dict[str, Any]:
        current = state["current"]
        question = state["pending_question"]
        assert current is not None
        assert question is not None
        answer = get_answer(state, question, phase="training", attempt=len(current.attempts) + 1)
        return {"pending_answer": answer}

    def examiner_grade(state: ExamState) -> dict[str, Any]:
        current = state["current"]
        question = state["pending_question"]
        assert current is not None
        assert question is not None
        answer = state.get("pending_answer") or ""
        topic = state["course"].topic(current.topic_id)
        evaluation = system.examiner.evaluate(topic, question, answer)
        attempt = Attempt(
            number=len(current.attempts) + 1,
            question=question,
            answer=answer,
            evaluation=evaluation,
        )
        return {"current": current.model_copy(update={"attempts": [*current.attempts, attempt]})}

    def route_after_grade(state: ExamState) -> Literal["explainer", "close_topic"]:
        current = state["current"]
        assert current is not None
        if current.attempts[-1].evaluation.score >= s.pass_threshold:
            return "close_topic"
        return "explainer"

    def route_after_explainer(state: ExamState) -> Literal["questioner", "close_topic"]:
        current = state["current"]
        assert current is not None
        if len(current.attempts) < s.max_attempts_per_topic:
            return "questioner"
        return "close_topic"

    def explainer_node(state: ExamState) -> dict[str, Any]:
        current = state["current"]
        assert current is not None
        last = current.attempts[-1]
        topic = state["course"].topic(current.topic_id)
        explanation = system.explainer.explain(topic, last.question, last.answer, last.evaluation)
        attempts = [*current.attempts[:-1], last.model_copy(update={"explanation": explanation})]
        notes = dict(state.get("notes", {}))
        notes[topic.id] = [*notes.get(topic.id, []), explanation]
        return {"current": current.model_copy(update={"attempts": attempts}), "notes": notes}

    def close_topic(state: ExamState) -> dict[str, Any]:
        current = state["current"]
        assert current is not None
        topic = state["course"].topic(current.topic_id)
        passed = current.attempts[-1].evaluation.score >= s.pass_threshold
        result = TopicResult(
            topic_id=topic.id,
            title=topic.title,
            status=TopicStatus.PASSED if passed else TopicStatus.NEEDS_REVIEW,
            attempts=current.attempts,
            is_review=current.is_review,
        )
        streak = 0 if passed else state.get("consecutive_failures", 0) + 1
        return {
            "results": [*state.get("results", []), result],
            "consecutive_failures": streak,
            "current": None,
            "pending_question": None,
            "pending_answer": None,
        }

    def route_after_close(state: ExamState) -> Literal["replan", "next_topic"]:
        streak = state.get("consecutive_failures", 0)
        if streak >= s.replan_after_consecutive_failures and topics_to_review(
            state.get("results", []), state.get("reviewed", []), streak
        ):
            return "replan"
        return "next_topic"

    def replan_node(state: ExamState) -> dict[str, Any]:
        results = state.get("results", [])
        streak = state.get("consecutive_failures", 0)
        failed_ids = topics_to_review(results, state.get("reviewed", []), streak)
        latest = {r.topic_id: r for r in results}
        failed = [latest[tid] for tid in failed_ids]
        plan = system.planner.revise(
            state["plan"],
            state["course"],
            failed=failed,
            done_ids={r.topic_id for r in results},
        )
        queue = [QueueEntry(topic_id=tid, is_review=True) for tid in failed_ids]
        return {
            "plan": plan,
            "queue": [*queue, *state.get("queue", [])],
            "reviewed": [*state.get("reviewed", []), *failed_ids],
            "consecutive_failures": 0,
        }

    def route_next(state: ExamState) -> Literal["questioner", "build_ticket"]:
        return "questioner" if state.get("current") else "build_ticket"

    def build_ticket(state: ExamState) -> dict[str, Any]:
        course = state["course"]
        topic_ids = select_ticket_topics(
            course, state["plan"], state.get("results", []), s.ticket_size
        )
        pools = {k: list(v) for k, v in state.get("pools", {}).items()}
        asked = {a.question.id for r in state.get("results", []) for a in r.attempts}
        chosen: list[Question] = []
        for tid, difficulty in zip(topic_ids, ticket_difficulties(len(topic_ids)), strict=True):
            taken = asked | {q.id for q in chosen}
            pool = pools.get(tid, [])
            question = system.examiner.ask(pool, taken, difficulty)
            if question is None:
                fresh = system.questioner.generate(course.topic(tid), avoid=[q.text for q in pool])
                pools[tid] = [*pool, *fresh]
                question = system.examiner.ask(pools[tid], taken, difficulty)
            if question is None:  # no fresh one: reuse a training question rather than abort
                log.warning("final ticket: reusing a training question for %s", tid)
                question = system.examiner.ask(pools[tid], {q.id for q in chosen}, difficulty)
            if question is None:
                question = system.examiner.ask(pools[tid], (), difficulty)
            if question is None:
                raise LLMError(f"модель не дала ни одного вопроса по теме {tid}")
            chosen.append(question)
        return {"ticket": ExamTicket(number=1, questions=chosen), "pools": pools}

    def ticket_answer(state: ExamState) -> dict[str, Any]:
        ticket = state["ticket"]
        assert ticket is not None
        index = len(state.get("ticket_answers", []))
        question = ticket.questions[index]
        answer = get_answer(state, question, phase="final", attempt=index + 1)
        return {"pending_question": question, "pending_answer": answer}

    def ticket_grade(state: ExamState) -> dict[str, Any]:
        question = state["pending_question"]
        assert question is not None
        answer = state.get("pending_answer") or ""
        topic = state["course"].topic(question.topic_id)
        evaluation = system.examiner.evaluate(topic, question, answer)
        answers = [
            *state.get("ticket_answers", []),
            TicketAnswer(question=question, answer=answer, evaluation=evaluation),
        ]
        return {"ticket_answers": answers, "pending_question": None, "pending_answer": None}

    def route_ticket(state: ExamState) -> Literal["ticket_answer", "finalize"]:
        ticket = state["ticket"]
        assert ticket is not None
        done = len(state.get("ticket_answers", []))
        return "ticket_answer" if done < len(ticket.questions) else "finalize"

    def finalize(state: ExamState) -> dict[str, Any]:
        ticket = state["ticket"]
        assert ticket is not None
        answers = state.get("ticket_answers", [])
        average = sum(a.evaluation.score for a in answers) / max(1, len(answers))
        return {
            "final": TicketResult(
                ticket=ticket, answers=answers, grade=FinalGrade.from_average(average)
            )
        }

    g: StateGraph[ExamState, None, ExamState, ExamState] = StateGraph(ExamState)
    g.add_node("planner", planner_node)
    g.add_node("next_topic", next_topic)
    g.add_node("questioner", questioner_node)
    g.add_node("examiner_ask", examiner_ask)
    g.add_node("answer", answer_node)
    g.add_node("examiner_grade", examiner_grade)
    g.add_node("explainer", explainer_node)
    g.add_node("close_topic", close_topic)
    g.add_node("replan", replan_node)
    g.add_node("build_ticket", build_ticket)
    g.add_node("ticket_answer", ticket_answer)
    g.add_node("ticket_grade", ticket_grade)
    g.add_node("finalize", finalize)

    g.add_edge(START, "planner")
    g.add_edge("planner", "next_topic")
    g.add_conditional_edges("next_topic", route_next)
    g.add_edge("questioner", "examiner_ask")
    g.add_edge("examiner_ask", "answer")
    g.add_edge("answer", "examiner_grade")
    g.add_conditional_edges("examiner_grade", route_after_grade)
    g.add_conditional_edges("explainer", route_after_explainer)
    g.add_conditional_edges("close_topic", route_after_close)
    g.add_edge("replan", "next_topic")
    g.add_edge("build_ticket", "ticket_answer")
    g.add_edge("ticket_answer", "ticket_grade")
    g.add_conditional_edges("ticket_grade", route_ticket)
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)


_STATE_TYPES: tuple[type, ...] = (
    Attempt,
    Course,
    Difficulty,
    Evaluation,
    ExamTicket,
    Explanation,
    FinalGrade,
    PlanItem,
    Question,
    QueueEntry,
    StudentLevel,
    StudyPlan,
    TicketAnswer,
    TicketResult,
    Topic,
    TopicProgress,
    TopicResult,
    TopicStatus,
)


def make_checkpointer() -> InMemorySaver:
    allowed = [(t.__module__, t.__qualname__) for t in _STATE_TYPES]
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))


def recursion_limit(course: Course, settings: Settings | None = None) -> int:
    """Each topic is visited at most twice: the first pass and one review."""
    attempts = settings.max_attempts_per_topic if settings else 2
    ticket = settings.ticket_size if settings else 5
    return 40 + len(course.topics) * 2 * max(2, attempts) * 8 + 2 * ticket
