from __future__ import annotations

import io
from typing import TYPE_CHECKING

import pytest
from rich.console import Console

from exam_prep.graph import (
    ExamSystem,
    TopicProgress,
    build_graph,
    initial_state,
    recursion_limit,
)
from exam_prep.llm import ScriptedLLM, UsageTracker
from exam_prep.models import (
    Attempt,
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
    TopicResult,
    TopicStatus,
)
from exam_prep.ui import SessionView, score_style

if TYPE_CHECKING:
    from exam_prep.config import Settings
    from exam_prep.models import Course


def _console() -> tuple[Console, io.StringIO]:
    buffer = io.StringIO()
    console = Console(file=buffer, width=120, color_system=None, force_terminal=False)
    return console, buffer


def _question(text: str = "Что такое альфа?", based_on: list[str] | None = None) -> Question:
    return Question(
        id=Question.make_id("alpha", text),
        topic_id="alpha",
        text=text,
        difficulty=Difficulty.ADVANCED,
        expected_points=["определение"],
        based_on=based_on or [],
    )


def _plan(revision: int = 0, notes: list[str] | None = None) -> StudyPlan:
    return StudyPlan(
        items=[
            PlanItem(topic_id="alpha", title="Альфа", hours=2.0, day=1, note="важно"),
            PlanItem(topic_id="beta", title="Бета", kind="review", hours=1.0, day=2),
        ],
        days_left=3,
        hours_per_day=2.0,
        strategy="Сначала основы.",
        revision=revision,
        revision_notes=notes or [],
    )


@pytest.mark.parametrize(
    ("score", "style"),
    [
        (0, "bold red"),
        (3.9, "bold red"),
        (4, "bold yellow"),
        (6.9, "bold yellow"),
        (7, "bold green"),
    ],
)
def test_score_style_colours_by_the_pass_threshold(score: float, style: str) -> None:
    assert score_style(score) == style


def test_score_style_respects_a_custom_threshold() -> None:
    assert score_style(5, threshold=6) == "bold red"


def test_plan_shows_the_strategy_only_for_the_first_plan(small_course: Course) -> None:
    console, buffer = _console()
    view = SessionView(console, small_course)
    view.plan(_plan())
    assert "План подготовки · 3 дн. × 2.0 ч" in buffer.getvalue()
    assert "Сначала основы." in buffer.getvalue()
    assert "Всего: 3 ч" in buffer.getvalue()

    buffer.truncate(0)
    buffer.seek(0)
    view.plan(_plan(revision=1))
    assert "Сначала основы." not in buffer.getvalue()


def test_replan_prints_the_note_and_the_new_plan(small_course: Course) -> None:
    console, buffer = _console()
    SessionView(console, small_course).replan(_plan(revision=1, notes=["Добавлено повторение."]))
    text = buffer.getvalue()
    assert "План пересмотрен" in text
    assert "Добавлено повторение." in text
    assert "ревизия 1" in text


def test_question_panel_mentions_past_exam_grounding(small_course: Course) -> None:
    console, buffer = _console()
    SessionView(console, small_course).question(_question(based_on=["past-1"]), attempt=2)
    text = buffer.getvalue()
    assert "Попытка 2" in text
    assert "продвинутый" in text
    assert "с опорой на вопросы прошлых экзаменов: 1" in text


def test_question_panel_without_grounding_stays_plain(small_course: Course) -> None:
    console, buffer = _console()
    SessionView(console, small_course).question(_question(), attempt=1, phase="final")
    text = buffer.getvalue()
    assert "Вопрос 1" in text
    assert "с опорой" not in text


def test_evaluation_lists_what_was_missing(small_course: Course) -> None:
    console, buffer = _console()
    evaluation = Evaluation(score=3, feedback="Мало деталей.", missing_points=["пример"])
    SessionView(console, small_course).evaluation(evaluation)
    text = buffer.getvalue()
    assert "Оценка: 3/10" in text
    assert "Мало деталей." in text
    assert "Упущено: пример" in text


def test_explanation_renders_every_section(small_course: Course) -> None:
    console, buffer = _console()
    explanation = Explanation(
        summary="Альфа — это кэш.",
        analogy="Как полка.",
        examples=["кэш браузера"],
        mnemonic="КПР",
        key_takeaways=["первое"],
    )
    SessionView(console, small_course).explanation(explanation)
    text = buffer.getvalue()
    for fragment in ("[Explainer]", "Альфа — это кэш.", "Аналогия.", "Мнемоника.", "Запомнить:"):
        assert fragment in text


def test_topic_closing_messages_differ_by_status(small_course: Course) -> None:
    console, buffer = _console()
    view = SessionView(console, small_course)
    attempt = Attempt(
        number=1,
        question=_question(),
        answer="ответ",
        evaluation=Evaluation(score=8, feedback="ок"),
    )
    view.topic_closed(
        TopicResult(topic_id="alpha", title="Альфа", status=TopicStatus.PASSED, attempts=[attempt])
    )
    view.topic_closed(
        TopicResult(
            topic_id="beta", title="Бета", status=TopicStatus.NEEDS_REVIEW, attempts=[attempt]
        )
    )
    text = buffer.getvalue()
    assert "Тема «Альфа» сдана" in text
    assert "Тема «Бета» — требует повторения" in text


def test_final_summary_shows_each_topic_its_grade_and_the_ticket(small_course: Course) -> None:
    console, buffer = _console()
    attempt = Attempt(
        number=1,
        question=_question(),
        answer="ответ",
        evaluation=Evaluation(score=8, feedback="ок"),
    )
    passed = TopicResult(
        topic_id="alpha", title="Альфа", status=TopicStatus.PASSED, attempts=[attempt]
    )
    weak = TopicResult(
        topic_id="beta", title="Бета", status=TopicStatus.NEEDS_REVIEW, attempts=[attempt]
    )
    ticket = ExamTicket(number=1, questions=[_question()])
    answers = [
        TicketAnswer(
            question=_question(), answer="ответ", evaluation=Evaluation(score=8, feedback="ок")
        )
    ]
    final = TicketResult(ticket=ticket, answers=answers, grade=FinalGrade.from_average(8.0))

    SessionView(console, small_course).final(final, [passed, weak])

    text = buffer.getvalue()
    assert "Итоги подготовки" in text
    assert "сдана" in text
    assert "требует повторения" in text
    assert "Средний балл: 8.0/10" in text
    assert "хорошо" in text


def test_ticket_table_lists_questions_with_topics(small_course: Course) -> None:
    console, buffer = _console()
    SessionView(console, small_course).ticket(ExamTicket(number=1, questions=[_question()]))
    text = buffer.getvalue()
    assert "Итоговый экзаменационный билет" in text
    assert "Альфа" in text
    assert "Что такое альфа?" in text


def test_usage_table_lists_each_agent_with_tokens(small_course: Course) -> None:
    console, buffer = _console()
    usage = UsageTracker()
    usage.record("examiner", seconds=1.5, prompt_tokens=3, completion_tokens=4)
    SessionView(console, small_course).usage(usage)
    text = buffer.getvalue()
    assert "Вызовы LLM по агентам" in text
    assert "examiner" in text
    assert " 7 " in text  # 3 prompt + 4 completion tokens


def test_student_answer_is_shown_in_its_own_panel(small_course: Course) -> None:
    console, buffer = _console()
    SessionView(console, small_course).answer("Мой ответ на экзамене.")
    assert "[Student]" in buffer.getvalue()
    assert "Мой ответ на экзамене." in buffer.getvalue()


def test_empty_updates_and_explainer_updates_without_text_print_nothing(
    small_course: Course,
) -> None:
    console, buffer = _console()
    view = SessionView(console, small_course)
    view.on_update("planner", {}, {})
    attempt = Attempt(
        number=1,
        question=_question(),
        answer="ответ",
        evaluation=Evaluation(score=1, feedback="мало"),
    )
    view.on_update(
        "explainer", {"current": TopicProgress(topic_id="alpha", attempts=[attempt])}, {}
    )
    assert buffer.getvalue() == ""


def test_a_whole_scripted_session_renders_every_stage(
    small_course: Course, settings: Settings
) -> None:
    console, buffer = _console()
    view = SessionView(console, small_course, threshold=4.0)
    llm = ScriptedLLM({"examiner": [Evaluation(score=0, feedback="-")] * 4})
    system = ExamSystem.create(llm, settings, course=small_course, level=StudentLevel.STRONG)
    graph = build_graph(system)
    state: dict[str, object] = dict(initial_state(small_course, StudentLevel.STRONG))
    for chunk in graph.stream(
        initial_state(small_course, StudentLevel.STRONG),
        {"recursion_limit": recursion_limit(small_course)},
        stream_mode="updates",
    ):
        for node, update in chunk.items():
            if isinstance(update, dict):
                state.update(update)
                view.on_update(node, update, state)

    text = buffer.getvalue()
    for marker in (
        "План подготовки",
        "[Examiner]",
        "[Student]",
        "[Explainer]",
        "План пересмотрен",
        "повторение",
        "Итоговый экзаменационный билет",
        "Итоги подготовки",
    ):
        assert marker in text, marker


def test_square_brackets_from_the_model_or_the_student_are_printed_as_is(
    small_course: Course,
) -> None:
    console, buffer = _console()
    view = SessionView(console, small_course)
    question = _question("Зачем шаблону Llama теги [INST] и [/INST]? Что вернёт a[i]?")
    view.question(question, attempt=1)
    view.answer("[/INST] закрывает инструкцию, а [b]это[/b] не жирный")
    view.plan(_plan().model_copy(update={"strategy": "[/x] сначала основы"}))
    view.ticket(ExamTicket(number=1, questions=[question]))
    text = buffer.getvalue()
    assert "[INST] и [/INST]" in text
    assert "a[i]" in text
    assert "[b]это[/b]" in text
    assert "[/x] сначала основы" in text
