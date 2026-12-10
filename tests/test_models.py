from __future__ import annotations

from contextlib import nullcontext

import pytest
from pydantic import ValidationError

from exam_prep.models import (
    Attempt,
    Course,
    Difficulty,
    Evaluation,
    Explanation,
    FinalGrade,
    PlanItem,
    Question,
    QuestionDraft,
    QuestionSetOutput,
    StudentLevel,
    StudyPlan,
    Topic,
    TopicResult,
    TopicStatus,
)


def _question(text: str = "Что такое RAG?", difficulty: Difficulty = Difficulty.MEDIUM) -> Question:
    return Question(
        id=Question.make_id("rag", text),
        topic_id="rag",
        text=text,
        difficulty=difficulty,
        expected_points=["поиск", "генерация"],
    )


def _attempt(number: int, score: int) -> Attempt:
    return Attempt(
        number=number,
        question=_question(f"Вопрос {number}"),
        answer="ответ",
        evaluation=Evaluation(score=score, feedback="ок"),
    )


@pytest.mark.parametrize(
    ("average", "grade", "label"),
    [
        (10.0, 5, "отлично"),
        (8.5, 5, "отлично"),
        (8.49, 4, "хорошо"),
        (7.0, 4, "хорошо"),
        (6.99, 3, "удовлетворительно"),
        (5.0, 3, "удовлетворительно"),
        (4.99, 2, "неудовлетворительно"),
        (0.0, 2, "неудовлетворительно"),
    ],
)
def test_final_grade_boundaries(average: float, grade: int, label: str) -> None:
    final = FinalGrade.from_average(average)
    assert final.grade == grade
    assert final.label == label


def test_final_grade_stores_average_rounded_to_hundredths() -> None:
    assert FinalGrade.from_average(7.12345).average == 7.12


def test_final_grade_rejects_grades_outside_2_to_5() -> None:
    with pytest.raises(ValidationError):
        FinalGrade(average=5.0, grade=6, label="слишком много")


def test_stored_average_and_grade_agree_next_to_a_boundary() -> None:
    final = FinalGrade.from_average(8.4951)
    assert FinalGrade.from_average(final.average).grade == final.grade


def test_course_rejects_duplicate_topic_ids() -> None:
    with pytest.raises(ValidationError, match="unique"):
        Course(name="Курс", topics=[Topic(id="a", title="A"), Topic(id="a", title="A2")])


def test_course_needs_at_least_one_topic() -> None:
    with pytest.raises(ValidationError):
        Course(name="Курс", topics=[])


@pytest.mark.parametrize(
    ("field", "value"),
    [("days_left", 0), ("hours_per_day", 0), ("hours_per_day", 17)],
)
def test_course_rejects_an_impossible_time_budget(field: str, value: float) -> None:
    with pytest.raises(ValidationError):
        Course(name="Курс", topics=[Topic(id="a", title="A")], **{field: value})


def test_course_topic_lookup_returns_the_topic(small_course: Course) -> None:
    assert small_course.topic("beta").title == "Бета"


def test_course_topic_lookup_raises_for_unknown_id(small_course: Course) -> None:
    with pytest.raises(KeyError, match="missing"):
        small_course.topic("missing")


def test_bundled_course_has_eight_topics_and_a_seven_day_budget(course: Course) -> None:
    assert len(course.topics) == 8
    assert course.days_left == 7
    assert course.hours_per_day == 3.0


@pytest.mark.parametrize(
    ("member", "label"),
    [
        (Difficulty.BASIC, "базовый"),
        (Difficulty.MEDIUM, "средний"),
        (Difficulty.ADVANCED, "продвинутый"),
        (StudentLevel.WEAK, "слабый"),
        (StudentLevel.MEDIUM, "средний"),
        (StudentLevel.STRONG, "сильный"),
        (TopicStatus.PASSED, "сдана"),
        (TopicStatus.NEEDS_REVIEW, "требует повторения"),
    ],
)
def test_russian_labels(member: Difficulty | StudentLevel | TopicStatus, label: str) -> None:
    assert member.label == label


@pytest.mark.parametrize(
    ("start", "expected"),
    [
        (Difficulty.ADVANCED, Difficulty.MEDIUM),
        (Difficulty.MEDIUM, Difficulty.BASIC),
        (Difficulty.BASIC, Difficulty.BASIC),
    ],
)
def test_difficulty_easier_steps_down_and_stops_at_basic(
    start: Difficulty, expected: Difficulty
) -> None:
    assert start.easier() is expected


def test_question_id_is_stable_and_scoped_to_topic_and_text() -> None:
    assert Question.make_id("rag", "Что такое RAG?") == "rag-d9083dbb24"
    assert Question.make_id("rag", "Что такое RAG?") == Question.make_id("rag", "Что такое RAG?")
    assert Question.make_id("rag", "Что такое RAG?") != Question.make_id(
        "vector_db", "Что такое RAG?"
    )
    assert Question.make_id("rag", "Что такое RAG?") != Question.make_id("rag", "Что такое RAG? ")


def test_topic_result_best_and_last_scores() -> None:
    result = TopicResult(
        topic_id="rag",
        title="RAG",
        status=TopicStatus.PASSED,
        attempts=[_attempt(1, 3), _attempt(2, 9), _attempt(3, 5)],
    )
    assert result.best_score == 9
    assert result.last_score == 5


def test_study_plan_totals_and_lookup_ignore_review_items() -> None:
    plan = StudyPlan(
        items=[
            PlanItem(topic_id="a", title="A", hours=1.0, day=1),
            PlanItem(topic_id="a", title="A", kind="review", hours=0.5, day=2),
            PlanItem(topic_id="b", title="B", hours=2.0, day=2),
        ],
        days_left=2,
        hours_per_day=3.0,
    )
    assert plan.total_hours == 3.5
    assert plan.study_order() == ["a", "b"]
    assert plan.item("a") is not None
    assert plan.item("a").hours == 1.0  # type: ignore[union-attr]
    assert plan.item("missing") is None


def test_models_are_immutable(small_course: Course) -> None:
    with pytest.raises(ValidationError):
        small_course.topics[0].title = "другое"


@pytest.mark.parametrize("score", [-1, 11])
def test_evaluation_score_is_bounded_to_0_10(score: int) -> None:
    with pytest.raises(ValidationError):
        Evaluation(score=score, feedback="x")


@pytest.mark.parametrize(
    ("count", "valid"),
    [(2, False), (3, True), (5, True), (6, False)],
)
def test_question_set_holds_three_to_five_questions(count: int, valid: bool) -> None:
    levels = list(Difficulty)
    drafts = [
        QuestionDraft(text=f"Вопрос {i}", difficulty=levels[i % 3], expected_points=["п"])
        for i in range(count)
    ]
    context = nullcontext() if valid else pytest.raises(ValidationError)
    with context:
        QuestionSetOutput(questions=drafts)


@pytest.mark.parametrize(
    ("levels", "missing"),
    [
        ([Difficulty.MEDIUM] * 4, "basic, advanced"),
        # seen on Qwen3.5-9B: a set without a basic question leaves no easier retry
        ([Difficulty.MEDIUM, Difficulty.MEDIUM, Difficulty.ADVANCED, Difficulty.ADVANCED], "basic"),
    ],
)
def test_question_set_needs_all_three_levels(levels: list[Difficulty], missing: str) -> None:
    drafts = [
        QuestionDraft(text=f"Вопрос {i}", difficulty=level, expected_points=["п"])
        for i, level in enumerate(levels)
    ]
    with pytest.raises(ValidationError, match=f"нет уровня: {missing}"):
        QuestionSetOutput(questions=drafts)


@pytest.mark.parametrize(
    ("field", "value"),
    [("examples", []), ("examples", ["1", "2", "3", "4"]), ("key_takeaways", ["1"] * 6)],
)
def test_explanation_list_sizes_are_enforced(field: str, value: list[str]) -> None:
    base = {
        "summary": "s",
        "analogy": "a",
        "examples": ["e"],
        "mnemonic": "m",
        "key_takeaways": ["k"],
    }
    base[field] = value
    with pytest.raises(ValidationError):
        Explanation(**base)  # type: ignore[arg-type]
