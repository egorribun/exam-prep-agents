from __future__ import annotations

import itertools
import logging
from typing import TYPE_CHECKING, Any

import pytest
from langgraph.types import Command

from exam_prep.agents import TicketGenerator
from exam_prep.agents.tickets import save_tickets
from exam_prep.graph import (
    ExamSystem,
    build_graph,
    initial_state,
    make_checkpointer,
    recursion_limit,
)
from exam_prep.llm import MockLLM, ScriptedLLM
from exam_prep.logic import final_statuses
from exam_prep.models import (
    Difficulty,
    Evaluation,
    FinalGrade,
    QuestionDraft,
    QuestionSetOutput,
    StudentLevel,
    TopicStatus,
)
from exam_prep.rag.embeddings import HashingEmbedder
from exam_prep.rag.seed import seed_bank
from exam_prep.rag.store import QuestionBank, make_qdrant_client

if TYPE_CHECKING:
    from pathlib import Path

    from exam_prep.config import Settings
    from exam_prep.models import Course

NODES = [
    "planner",
    "next_topic",
    "questioner",
    "examiner_ask",
    "answer",
    "examiner_grade",
    "explainer",
    "close_topic",
    "replan",
    "build_ticket",
    "ticket_answer",
    "ticket_grade",
    "finalize",
]
HUMAN_ANSWER = "подробный ответ " * 30  # 60 words: the mock examiner gives it 8/10
ORDER = list(Difficulty)


def _always_zero(_system: str, _user: str, _schema: object) -> Evaluation:
    return Evaluation(score=0, feedback="Мимо.")


def _run(
    course: Course,
    settings: Settings,
    llm: ScriptedLLM,
    *,
    level: StudentLevel | None = StudentLevel.STRONG,
    bank: QuestionBank | None = None,
) -> dict[str, Any]:
    system = ExamSystem.create(llm, settings, course=course, level=level, bank=bank)
    graph = build_graph(system)
    return dict(
        graph.invoke(initial_state(course, level), {"recursion_limit": recursion_limit(course)})
    )


def _agents(llm: ScriptedLLM) -> list[str]:
    return [agent for agent, _ in llm.calls]


def test_strong_student_passes_every_topic_first_try_without_explanations(
    small_course: Course, settings: Settings
) -> None:
    llm = ScriptedLLM()
    state = _run(small_course, settings, llm)

    results = state["results"]
    assert sorted(r.topic_id for r in results) == sorted(t.id for t in small_course.topics)
    assert all(r.status is TopicStatus.PASSED for r in results)
    assert all(len(r.attempts) == 1 for r in results)
    assert "explainer" not in _agents(llm)
    assert state["plan"].revision == 0
    assert state["final"] is not None


def test_failed_attempt_gets_one_explanation_and_an_easier_or_equal_retry(
    small_course: Course, settings: Settings
) -> None:
    llm = ScriptedLLM(
        {"examiner": [Evaluation(score=0, feedback="Мимо."), Evaluation(score=8, feedback="Да.")]}
    )
    state = _run(small_course, settings, llm)

    first_topic = state["results"][0]
    assert first_topic.status is TopicStatus.PASSED
    assert [a.evaluation.score for a in first_topic.attempts] == [0, 8]
    explanations = [a for r in state["results"] for a in r.attempts if a.explanation is not None]
    assert len(explanations) == 1

    failed, retry = first_topic.attempts
    assert retry.question.id != failed.question.id
    assert ORDER.index(retry.question.difficulty) <= ORDER.index(failed.question.difficulty)
    assert _agents(llm).count("explainer") == 1

    # the retry is answered by a student who has read the explanation
    student_prompts = [prompt for agent, prompt in llm.calls if agent == "student"]
    assert "<studied>0</studied>" in student_prompts[0]
    assert "<studied>1</studied>" in student_prompts[1]


def test_two_failed_attempts_mark_the_topic_needs_review_and_move_on(
    small_course: Course, settings: Settings
) -> None:
    llm = ScriptedLLM(
        {"examiner": [Evaluation(score=0, feedback="-"), Evaluation(score=1, feedback="-")]}
    )
    state = _run(small_course, settings, llm)

    first_topic = state["results"][0]
    assert first_topic.status is TopicStatus.NEEDS_REVIEW
    assert len(first_topic.attempts) == 2
    # the last failed answer is explained too
    assert all(a.explanation is not None for a in first_topic.attempts)
    assert _agents(llm).count("explainer") == 2
    # one failed topic is not a streak: no replan and no review visit
    assert len(state["results"]) == len(small_course.topics)
    assert state["plan"].revision == 0
    assert state["final"] is not None


def test_two_consecutive_failures_trigger_one_replan_and_one_review_per_topic(
    small_course: Course, settings: Settings
) -> None:
    llm = ScriptedLLM({"examiner": [Evaluation(score=0, feedback="-")] * 4})
    state = _run(small_course, settings, llm)

    results = state["results"]
    reviews = [r for r in results if r.is_review]
    assert state["plan"].revision == 1
    assert len(state["plan"].revision_notes) == 1
    assert _agents(llm).count("replanner") == 1
    assert {r.topic_id for r in reviews} == {r.topic_id for r in results[:2]}
    assert len(reviews) == len({r.topic_id for r in reviews})
    assert all(r.status is TopicStatus.PASSED for r in reviews)
    assert state["final"] is not None


def test_examiner_that_always_fails_still_terminates_within_the_visit_bound(
    small_course: Course, settings: Settings
) -> None:
    llm = ScriptedLLM({"examiner": [_always_zero] * 200})
    system = ExamSystem.create(llm, settings, course=small_course, level=StudentLevel.STRONG)
    graph = build_graph(system)
    last: dict[str, Any] = {}
    for values in graph.stream(
        initial_state(small_course, StudentLevel.STRONG),
        {"recursion_limit": recursion_limit(small_course)},
        stream_mode="values",
    ):
        last = dict(values)
        if last.get("current") is None and not last.get("queue") and last.get("results"):
            break

    results = last["results"]
    assert len(results) <= 2 * len(small_course.topics)
    latest = final_statuses(results)
    assert set(latest) == {t.id for t in small_course.topics}
    assert all(r.status is TopicStatus.NEEDS_REVIEW for r in latest.values())


def test_examiner_that_always_fails_still_produces_a_final_grade(
    small_course: Course, settings: Settings
) -> None:
    llm = ScriptedLLM({"examiner": [_always_zero] * 200})
    state = _run(small_course, settings, llm)
    assert state["final"].grade.grade == 2


def test_ticket_pulls_fresh_questions_when_the_pools_run_dry(
    small_course: Course, settings: Settings
) -> None:
    counter = itertools.count()

    def fresh_questions(_system: str, _user: str, _schema: object) -> QuestionSetOutput:
        n = next(counter)
        return QuestionSetOutput(
            questions=[
                QuestionDraft(
                    text=f"Новый вопрос {n}.{i}",
                    difficulty=ORDER[i],
                    expected_points=["пункт"],
                )
                for i in range(3)
            ]
        )

    llm = ScriptedLLM({"examiner": [_always_zero] * 200, "questioner": [fresh_questions] * 200})
    state = _run(small_course, settings, llm)

    asked = {a.question.id for r in state["results"] for a in r.attempts}
    ticket_ids = {a.question.id for a in state["final"].answers}
    assert len(ticket_ids) == settings.ticket_size
    assert ticket_ids.isdisjoint(asked)
    assert state["final"].grade.grade == 2


@pytest.mark.parametrize(
    "script",
    [
        pytest.param({}, id="all-pass"),
        pytest.param(
            {"examiner": [Evaluation(score=0, feedback="-"), Evaluation(score=8, feedback="+")]},
            id="one-retry",
        ),
    ],
)
def test_final_ticket_has_fresh_questions_and_a_grade_matching_its_average(
    small_course: Course, settings: Settings, script: dict[str, list[object]]
) -> None:
    state = _run(small_course, settings, ScriptedLLM(script))
    final = state["final"]

    asked = {a.question.id for r in state["results"] for a in r.attempts}
    assert len(final.ticket.questions) == settings.ticket_size
    assert {q.id for q in final.ticket.questions}.isdisjoint(asked)
    assert {q.topic_id for q in final.ticket.questions} <= {t.id for t in small_course.topics}
    average = sum(a.evaluation.score for a in final.answers) / len(final.answers)
    assert final.grade == FinalGrade.from_average(average)


def test_human_mode_pauses_for_each_answer_and_resumes_to_a_final_grade(
    small_course: Course, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    llm = ScriptedLLM()
    system = ExamSystem.create(llm, settings, course=small_course, level=None)
    graph = build_graph(system, checkpointer=make_checkpointer())
    config = {
        "configurable": {"thread_id": "human-session"},
        "recursion_limit": recursion_limit(small_course),
    }

    result: dict[str, Any] = dict(graph.invoke(initial_state(small_course), config))
    payloads: list[dict[str, Any]] = []
    while "__interrupt__" in result:
        payloads.append(result["__interrupt__"][0].value)
        result = dict(graph.invoke(Command(resume=HUMAN_ANSWER), config))

    assert [p["phase"] for p in payloads] == ["training"] * 3 + ["final"] * 5
    for payload in payloads:
        assert {"phase", "topic", "question", "attempt"} <= payload.keys()
        assert payload["question"]
    assert "__interrupt__" not in result
    assert result["final"].grade.average == pytest.approx(8.0)
    assert result["final"].grade.grade == 4
    assert "Deserializing unregistered type" not in caplog.text
    assert "Blocked deserialization" not in caplog.text


def test_graph_diagram_lists_every_agent_node(small_course: Course, settings: Settings) -> None:
    graph = build_graph(ExamSystem.create(MockLLM(), settings, course=small_course))
    diagram = graph.get_graph().draw_mermaid()
    for node in NODES:
        assert node in diagram


def test_recursion_limit_allows_two_visits_per_topic_with_two_attempts(
    small_course: Course,
) -> None:
    assert recursion_limit(small_course) == 40 + len(small_course.topics) * 2 * 2 * 8 + 2 * 5


def test_recursion_limit_grows_with_the_attempt_limit(
    small_course: Course, settings: Settings
) -> None:
    four = settings.model_copy(update={"max_attempts_per_topic": 4})
    assert recursion_limit(small_course, four) > recursion_limit(small_course, settings)


def test_disabled_rag_ignores_a_bank_that_is_passed_in(
    small_course: Course, settings: Settings
) -> None:
    bank = QuestionBank(make_qdrant_client(":memory:"), HashingEmbedder(), "unused")
    system = ExamSystem.create(
        ScriptedLLM(),
        settings.model_copy(update={"rag_enabled": False}),
        course=small_course,
        bank=bank,
    )
    assert system.questioner.bank is None


def test_questions_are_grounded_in_the_question_bank(
    small_course: Course, settings: Settings, tmp_path: Path
) -> None:
    tickets = TicketGenerator(MockLLM()).generate(small_course, variants=2, size=3)
    path = tmp_path / "tickets.json"
    save_tickets(tickets, small_course, path)
    bank = QuestionBank(make_qdrant_client(":memory:"), HashingEmbedder(), "past")
    seed_bank(bank, small_course, path, recreate=False)

    state = _run(small_course, settings, ScriptedLLM(), bank=bank)

    first_question = state["results"][0].attempts[0].question
    assert first_question.based_on


def test_a_review_visit_reuses_an_earlier_question_when_the_model_only_repeats_itself(
    small_course: Course, settings: Settings
) -> None:
    def same_set(_system: str, _user: str, _schema: object) -> QuestionSetOutput:
        return QuestionSetOutput(
            questions=[
                QuestionDraft(text="Вопрос А", difficulty=Difficulty.BASIC, expected_points=["п"]),
                QuestionDraft(text="вопрос а", difficulty=Difficulty.MEDIUM, expected_points=["п"]),
                QuestionDraft(
                    text="Вопрос Б", difficulty=Difficulty.ADVANCED, expected_points=["п"]
                ),
            ]
        )

    llm = ScriptedLLM({"examiner": [_always_zero] * 200, "questioner": [same_set] * 200})
    state = _run(small_course, settings, llm)

    reviews = [r for r in state["results"] if r.is_review]
    assert reviews
    for review in reviews:
        first_pass = next(
            r for r in state["results"] if r.topic_id == review.topic_id and not r.is_review
        )
        assert review.attempts[0].question.id != first_pass.attempts[-1].question.id
    assert state["final"] is not None
