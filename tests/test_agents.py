from __future__ import annotations

import json
import logging
from collections import Counter
from typing import TYPE_CHECKING

import pytest

from exam_prep.agents import Examiner, Explainer, Planner, Questioner, Student, TicketGenerator
from exam_prep.agents.tickets import (
    load_tickets,
    save_tickets,
    tickets_markdown,
    tickets_to_past_questions,
)
from exam_prep.llm import ScriptedLLM
from exam_prep.logic import FINAL_REHEARSAL_ID
from exam_prep.models import (
    Attempt,
    Difficulty,
    Evaluation,
    ExamTicket,
    Explanation,
    PastQuestion,
    Question,
    QuestionDraft,
    QuestionSetOutput,
    StudentLevel,
    TicketDraftOutput,
    TicketQuestionDraft,
    TopicResult,
    TopicStatus,
)
from exam_prep.rag.embeddings import HashingEmbedder
from exam_prep.rag.store import QuestionBank, make_qdrant_client

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from exam_prep.models import Course


def _question(
    topic_id: str = "alpha",
    text: str = "Что такое альфа?",
    expected: list[str] | None = None,
) -> Question:
    return Question(
        id=Question.make_id(topic_id, text),
        topic_id=topic_id,
        text=text,
        difficulty=Difficulty.MEDIUM,
        expected_points=expected or ["определение", "пример"],
    )


def _failed(topic_id: str) -> TopicResult:
    question = _question(topic_id, f"Вопрос про {topic_id}")
    attempt = Attempt(
        number=1,
        question=question,
        answer="не знаю",
        evaluation=Evaluation(score=0, feedback="нет", missing_points=["определение"]),
    )
    return TopicResult(
        topic_id=topic_id,
        title=topic_id.capitalize(),
        status=TopicStatus.NEEDS_REVIEW,
        attempts=[attempt],
    )


def _bank() -> QuestionBank:
    return QuestionBank(make_qdrant_client(":memory:"), HashingEmbedder(), "past_questions")


@pytest.mark.parametrize("answer", ["", "   ", "не знаю", "Не помню.", "-", "пропуск", "skip"])
def test_missing_answers_score_zero_without_calling_the_llm(
    small_course: Course, answer: str
) -> None:
    llm = ScriptedLLM()
    question = _question(expected=["определение", "пример"])
    result = Examiner(llm).evaluate(small_course.topic("alpha"), question, answer)
    assert result.score == 0
    assert result.missing_points == ["определение", "пример"]
    assert llm.calls == []


def test_real_answers_are_graded_by_the_model(
    small_course: Course, make_evaluation: Callable[..., Evaluation]
) -> None:
    llm = ScriptedLLM({"examiner": [make_evaluation(6, "Хорошо.")]})
    result = Examiner(llm).evaluate(small_course.topic("alpha"), _question(), "  Подробный ответ  ")
    assert result.score == 6
    agent, prompt = llm.calls[0]
    assert agent == "examiner"
    assert "<answer>Подробный ответ</answer>" in prompt
    assert "<expected>" in prompt
    assert "определение" in prompt


def test_examiner_ask_picks_by_difficulty_and_skips_asked_questions() -> None:
    easy = Question(
        id="easy", topic_id="alpha", text="easy", difficulty=Difficulty.BASIC, expected_points=["x"]
    )
    hard = easy.model_copy(update={"id": "hard", "difficulty": Difficulty.ADVANCED})
    picked = Examiner.ask([easy, hard], ["hard"], Difficulty.ADVANCED)
    assert picked is not None
    assert picked.id == "easy"


def test_questioner_drops_avoided_and_duplicate_questions(small_course: Course) -> None:
    drafts = [
        QuestionDraft(
            text="  ЧТО ТАКОЕ АЛЬФА?  ", difficulty=Difficulty.BASIC, expected_points=["p"]
        ),
        QuestionDraft(text="Новый вопрос А", difficulty=Difficulty.BASIC, expected_points=["p"]),
        QuestionDraft(text="новый вопрос а", difficulty=Difficulty.MEDIUM, expected_points=["p"]),
        QuestionDraft(text="Новый вопрос Б", difficulty=Difficulty.ADVANCED, expected_points=["p"]),
    ]
    llm = ScriptedLLM({"questioner": [QuestionSetOutput(questions=drafts)]})
    questions = Questioner(llm, count=3).generate(
        small_course.topic("alpha"), avoid=["что такое альфа?"]
    )
    assert [q.text for q in questions] == ["Новый вопрос А", "Новый вопрос Б"]
    assert "<avoid>" in llm.calls[0][1]


def test_questioner_removes_a_difficulty_label_the_model_prepended(small_course: Course) -> None:
    drafts = [
        QuestionDraft(
            text="basic: Что такое альфа?", difficulty=Difficulty.BASIC, expected_points=["p"]
        ),
        QuestionDraft(
            text="Medium - Как устроена бета?", difficulty=Difficulty.MEDIUM, expected_points=["p"]
        ),
        QuestionDraft(text="Опишите гамму.", difficulty=Difficulty.ADVANCED, expected_points=["p"]),
    ]
    llm = ScriptedLLM({"questioner": [QuestionSetOutput(questions=drafts)]})
    questions = Questioner(llm, count=3).generate(small_course.topic("alpha"))
    assert [q.text for q in questions] == [
        "Что такое альфа?",
        "Как устроена бета?",
        "Опишите гамму.",
    ]


def test_ticket_questions_lose_a_difficulty_label_too(small_course: Course) -> None:
    draft = TicketDraftOutput(
        questions=[
            TicketQuestionDraft(
                topic_id="alpha",
                text="advanced: Спроектируйте решение.",
                difficulty=Difficulty.BASIC,
            ),
            TicketQuestionDraft(
                topic_id="beta", text="Что такое бета?", difficulty=Difficulty.MEDIUM
            ),
            TicketQuestionDraft(
                topic_id="gamma", text="Опишите гамму.", difficulty=Difficulty.ADVANCED
            ),
        ]
    )
    (ticket,) = TicketGenerator(ScriptedLLM({"ticket_generator": [draft]})).generate(
        small_course, variants=1, size=3
    )
    assert [q.text for q in ticket.questions] == [
        "Спроектируйте решение.",
        "Что такое бета?",
        "Опишите гамму.",
    ]


def test_questioner_grounds_questions_in_past_exam_examples(small_course: Course) -> None:
    bank = _bank()
    past = [
        PastQuestion(
            id="past-1",
            topic_id="alpha",
            topic_title="Альфа",
            text="Что такое альфа-канал в изображениях?",
            difficulty=Difficulty.BASIC,
        ),
        PastQuestion(
            id="past-2",
            topic_id="alpha",
            topic_title="Альфа",
            text="Как устроен альфа-фильтр?",
            difficulty=Difficulty.MEDIUM,
        ),
    ]
    bank.upsert(past)
    llm = ScriptedLLM()
    questioner = Questioner(llm, bank=bank, count=3, rag_top_k=2)

    questions = questioner.generate(small_course.topic("alpha"))

    assert len(questions) == 3
    assert set(questions[0].based_on) == {"past-1", "past-2"}
    assert len(questioner.last_retrieved) == 2
    assert any("<past_questions>" in prompt for _, prompt in llm.calls)


class _BrokenBank:
    def similar(self, *_args: object, **_kwargs: object) -> list[PastQuestion]:
        raise ConnectionError("qdrant недоступен")


def test_questioner_keeps_working_without_rag_when_the_bank_fails(
    small_course: Course, caplog: pytest.LogCaptureFixture
) -> None:
    questioner = Questioner(ScriptedLLM(), bank=_BrokenBank(), count=3)  # type: ignore[arg-type]
    with caplog.at_level(logging.WARNING):
        questions = questioner.generate(small_course.topic("alpha"))
    assert len(questions) == 3
    assert questioner.last_retrieved == []
    assert any("RAG недоступен" in record.getMessage() for record in caplog.records)


def test_questioner_without_a_bank_does_not_retrieve(small_course: Course) -> None:
    llm = ScriptedLLM()
    questions = Questioner(llm, count=3).generate(small_course.topic("beta"))
    assert all(q.based_on == [] for q in questions)
    assert not any("<past_questions>" in prompt for _, prompt in llm.calls)


def test_difficulty_mix_counts_every_level() -> None:
    questions = [
        Question(id=str(i), topic_id="a", text="t", difficulty=d, expected_points=["p"])
        for i, d in enumerate([Difficulty.BASIC, Difficulty.BASIC, Difficulty.ADVANCED])
    ]
    mix = Questioner.difficulty_mix(questions)
    assert mix == {Difficulty.BASIC: 2, Difficulty.MEDIUM: 0, Difficulty.ADVANCED: 1}


def test_student_prompt_reports_the_studied_count_and_explanation_notes(
    small_course: Course,
) -> None:
    explanation = Explanation(
        summary="Альфа — это кэш для часто используемых данных.",
        analogy="Как полка рядом с рабочим столом.",
        examples=["кэш браузера"],
        mnemonic="КПР",
        key_takeaways=["первое", "второе"],
    )
    llm = ScriptedLLM()
    Student(llm, StudentLevel.WEAK, course="Курс").answer(
        small_course.topic("alpha"), _question(), [explanation]
    )
    prompt = llm.calls[-1][1]
    assert "<studied>1</studied>" in prompt
    assert "<notes>" in prompt
    assert "Альфа — это кэш" in prompt
    assert "первое; второе" in prompt


def test_student_without_notes_reports_nothing_studied(small_course: Course) -> None:
    llm = ScriptedLLM()
    answer = Student(llm, StudentLevel.STRONG, course="Курс").answer(
        small_course.topic("alpha"), _question()
    )
    prompt = llm.calls[-1][1]
    assert "<studied>0</studied>" in prompt
    assert "<notes>" not in prompt
    assert answer.strip()


@pytest.mark.parametrize("level", list(StudentLevel))
def test_student_persona_names_the_course_and_the_level(level: StudentLevel) -> None:
    student = Student(ScriptedLLM(), level, course="LLM-агенты")
    assert "«LLM-агенты»" in student.system
    assert f"<level>{level.value}</level>" in student.system


def test_explainer_sends_the_answer_feedback_and_missing_points(
    small_course: Course, make_evaluation: Callable[..., Evaluation]
) -> None:
    llm = ScriptedLLM()
    evaluation = make_evaluation(2, "Мало деталей.", missing_points=["пример"])
    explanation = Explainer(llm).explain(
        small_course.topic("alpha"), _question(), "  Ответ студента  ", evaluation
    )
    assert isinstance(explanation, Explanation)
    prompt = llm.calls[0][1]
    assert "<answer>Ответ студента</answer>" in prompt
    assert "<feedback>Мало деталей.</feedback>" in prompt
    assert "<missing>" in prompt


def test_explainer_marks_an_empty_answer(
    small_course: Course, make_evaluation: Callable[..., Evaluation]
) -> None:
    llm = ScriptedLLM()
    Explainer(llm).explain(small_course.topic("alpha"), _question(), "   ", make_evaluation(0))
    assert "(нет ответа)" in llm.calls[0][1]


def test_planner_passes_the_budget_and_builds_a_full_plan(small_course: Course) -> None:
    llm = ScriptedLLM()
    plan = Planner(llm).make_plan(small_course, days_left=5, hours_per_day=2.0)
    assert (plan.days_left, plan.hours_per_day) == (5, 2.0)
    assert sorted(plan.study_order()) == sorted(t.id for t in small_course.topics)
    assert plan.items[-1].topic_id == FINAL_REHEARSAL_ID
    assert "<budget_hours>9.0</budget_hours>" in llm.calls[0][1]


def test_planner_defaults_to_the_course_budget(small_course: Course) -> None:
    plan = Planner(ScriptedLLM()).make_plan(small_course)
    assert plan.days_left == small_course.days_left
    assert plan.hours_per_day == small_course.hours_per_day


def test_planner_plan_for_the_bundled_course_uses_the_whole_budget(course: Course) -> None:
    plan = Planner(ScriptedLLM()).make_plan(course)
    assert plan.total_hours == course.days_left * course.hours_per_day


def test_planner_revise_adds_review_blocks_for_failed_topics(small_course: Course) -> None:
    llm = ScriptedLLM()
    planner = Planner(llm)
    plan = planner.make_plan(small_course)
    revised = planner.revise(plan, small_course, failed=[_failed("alpha")], done_ids=["alpha"])
    assert revised.revision == 1
    reviews = [i for i in revised.items if i.kind == "review" and i.topic_id == "alpha"]
    assert len(reviews) == 1
    assert reviews[0].hours == 1.5  # the mock replanner's block size
    assert len(revised.revision_notes) == 1
    assert llm.calls[-1][0] == "replanner"


def test_slots_cover_every_topic_equally_when_each_ticket_fits_the_topics(course: Course) -> None:
    tickets = TicketGenerator.plan_slots(course, variants=8, size=5)
    counts = Counter(tid for ticket in tickets for tid, _ in ticket)
    assert set(counts) == {t.id for t in course.topics}
    assert set(counts.values()) == {5}
    assert all(len({tid for tid, _ in ticket}) == 5 for ticket in tickets)


def test_slots_rotate_the_difficulty_shape_between_tickets(course: Course) -> None:
    first, second = TicketGenerator.plan_slots(course, variants=2, size=5)
    assert [d for _, d in first] == [
        Difficulty.BASIC,
        Difficulty.MEDIUM,
        Difficulty.MEDIUM,
        Difficulty.MEDIUM,
        Difficulty.ADVANCED,
    ]
    assert [d for _, d in second] == [
        Difficulty.MEDIUM,
        Difficulty.MEDIUM,
        Difficulty.MEDIUM,
        Difficulty.ADVANCED,
        Difficulty.BASIC,
    ]


def test_every_topic_is_on_a_ticket_when_the_course_is_smaller_than_the_ticket(
    small_course: Course,
) -> None:
    (ticket,) = TicketGenerator.plan_slots(small_course, variants=1, size=5)
    assert {tid for tid, _ in ticket} == {"alpha", "beta", "gamma"}
    assert len(ticket) == 5


def test_reused_topics_are_spread_evenly(small_course: Course) -> None:
    tickets = TicketGenerator.plan_slots(small_course, variants=3, size=5)
    counts = Counter(tid for ticket in tickets for tid, _ in ticket)
    assert max(counts.values()) - min(counts.values()) <= 1


def test_generate_takes_topic_and_difficulty_from_the_slot_not_the_model(
    small_course: Course,
) -> None:
    wrong = TicketDraftOutput(
        questions=[
            TicketQuestionDraft(
                topic_id="ghost", text=f"Вопрос {i}", difficulty=Difficulty.ADVANCED
            )
            for i in (1, 2, 3)
        ]
    )
    llm = ScriptedLLM({"ticket_generator": [wrong]})
    (ticket,) = TicketGenerator(llm).generate(small_course, variants=1, size=3)
    assert [q.topic_id for q in ticket.questions] == ["alpha", "beta", "gamma"]
    assert [q.difficulty for q in ticket.questions] == [
        Difficulty.BASIC,
        Difficulty.MEDIUM,
        Difficulty.ADVANCED,
    ]
    assert [q.text for q in ticket.questions] == ["Вопрос 1", "Вопрос 2", "Вопрос 3"]
    assert "<slots>" in llm.calls[0][1]


def test_every_ticket_has_as_many_questions_as_slots(small_course: Course) -> None:
    short = TicketDraftOutput(
        questions=[TicketQuestionDraft(topic_id="alpha", text="Один", difficulty=Difficulty.BASIC)]
    )
    (ticket,) = TicketGenerator(ScriptedLLM({"ticket_generator": [short]})).generate(
        small_course, variants=1, size=3
    )
    assert len(ticket.questions) == 3


def test_generate_asks_the_model_to_avoid_questions_written_earlier(small_course: Course) -> None:
    draft = TicketDraftOutput(
        questions=[
            TicketQuestionDraft(topic_id="alpha", text="Один", difficulty=Difficulty.BASIC),
            TicketQuestionDraft(topic_id="beta", text="Два", difficulty=Difficulty.MEDIUM),
            TicketQuestionDraft(topic_id="gamma", text="Три", difficulty=Difficulty.ADVANCED),
        ]
    )
    llm = ScriptedLLM({"ticket_generator": [draft, draft]})
    TicketGenerator(llm).generate(small_course, variants=2, size=3)
    assert "<avoid>[]</avoid>" in llm.calls[0][1]
    assert "Один" in llm.calls[1][1]
    assert "Два" in llm.calls[1][1]


def test_saved_tickets_load_back_unchanged(small_course: Course, tmp_path: Path) -> None:
    tickets = TicketGenerator(ScriptedLLM()).generate(small_course, variants=2, size=3)
    path = tmp_path / "nested" / "tickets.json"
    save_tickets(tickets, small_course, path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["course"] == small_course.name
    assert "expected_points" not in payload["tickets"][0]["questions"][0]
    assert load_tickets(path) == tickets


def test_tickets_markdown_numbers_questions_and_names_topics(small_course: Course) -> None:
    question = _question("alpha", "Что такое альфа?")
    text = tickets_markdown([ExamTicket(number=1, questions=[question])], small_course)
    assert text.startswith("# Экзаменационные билеты — Мини-курс")
    assert "## Билет №1" in text
    assert "1. Что такое альфа?" in text
    assert "Тема: Альфа" in text


def test_tickets_become_past_questions_with_their_ticket_number(small_course: Course) -> None:
    question = _question("beta", "Какие ограничения есть у механизма?")
    past = tickets_to_past_questions([ExamTicket(number=2, questions=[question])], small_course)
    assert len(past) == 1
    assert past[0].id == question.id
    assert past[0].ticket == 2
    assert past[0].topic_title == "Бета"
