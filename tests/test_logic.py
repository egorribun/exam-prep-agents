from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from exam_prep.logic import (
    FINAL_REHEARSAL_ID,
    assign_days,
    build_plan,
    final_statuses,
    pick_question,
    revise_plan,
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
    PlanItem,
    PlannerOutput,
    Question,
    ReplanOutput,
    ReviewDraft,
    StudyPlan,
    Topic,
    TopicAssessmentDraft,
    TopicResult,
    TopicStatus,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def _assessment(
    topic_id: str, *, hours: float = 2.0, importance: int = 3, complexity: int = 3
) -> TopicAssessmentDraft:
    return TopicAssessmentDraft(
        topic_id=topic_id,
        complexity=complexity,
        importance=importance,
        hours=hours,
        rationale="Причина выбора.",
    )


def _draft(*assessments: TopicAssessmentDraft) -> PlannerOutput:
    return PlannerOutput(assessments=list(assessments), strategy="Стратегия.")


def _course(*ids: str, days_left: int = 7, hours_per_day: float = 3.0) -> Course:
    return Course(
        name="Тест",
        days_left=days_left,
        hours_per_day=hours_per_day,
        topics=[Topic(id=i, title=i.capitalize()) for i in ids],
    )


def _question(topic_id: str, text: str, difficulty: Difficulty = Difficulty.MEDIUM) -> Question:
    return Question(
        id=Question.make_id(topic_id, text),
        topic_id=topic_id,
        text=text,
        difficulty=difficulty,
        expected_points=["пункт"],
    )


def _result(topic_id: str, *, passed: bool, is_review: bool = False) -> TopicResult:
    attempt = Attempt(
        number=1,
        question=_question(topic_id, f"Вопрос про {topic_id}"),
        answer="ответ",
        evaluation=Evaluation(score=8 if passed else 1, feedback="ок"),
    )
    return TopicResult(
        topic_id=topic_id,
        title=topic_id.capitalize(),
        status=TopicStatus.PASSED if passed else TopicStatus.NEEDS_REVIEW,
        attempts=[attempt],
        is_review=is_review,
    )


def _study(topic_id: str, hours: float, day: int = 1) -> PlanItem:
    return PlanItem(topic_id=topic_id, title=topic_id.capitalize(), hours=hours, day=day)


def _rehearsal(hours: float) -> PlanItem:
    return PlanItem(topic_id=FINAL_REHEARSAL_ID, title="Итоговый билет", kind="review", hours=hours)


def _ids(items: Sequence[PlanItem]) -> list[str]:
    return [i.topic_id for i in items]


def test_every_course_topic_appears_exactly_once() -> None:
    course = _course("alpha", "beta", "gamma")
    plan = build_plan(
        course,
        _draft(_assessment("alpha"), _assessment("beta"), _assessment("gamma")),
        days_left=7,
        hours_per_day=3.0,
    )
    assert sorted(plan.study_order()) == ["alpha", "beta", "gamma"]


def test_hallucinated_topic_ids_are_dropped() -> None:
    course = _course("alpha", "beta")
    draft = _draft(_assessment("alpha"), _assessment("ghost"), _assessment("beta"))
    plan = build_plan(course, draft, days_left=7, hours_per_day=3.0)
    assert "ghost" not in _ids(plan.items)


def test_missing_topics_get_neutral_defaults() -> None:
    course = _course("alpha", "beta", "gamma")
    plan = build_plan(course, _draft(_assessment("alpha", hours=4.0)), 7, 3.0)
    alpha, beta, gamma = plan.item("alpha"), plan.item("beta"), plan.item("gamma")
    assert alpha is not None
    assert alpha.note == "Причина выбора."
    assert beta is not None
    assert gamma is not None
    assert beta.note.startswith("Оценка по умолчанию")
    assert (beta.complexity, beta.importance) == (3, 3)
    assert beta.hours == gamma.hours


def test_study_order_is_importance_then_course_order() -> None:
    course = _course("alpha", "beta", "gamma")
    draft = _draft(
        _assessment("alpha", importance=3),
        _assessment("beta", importance=5),
        _assessment("gamma", importance=5),
    )
    plan = build_plan(course, draft, 7, 3.0)
    assert plan.study_order() == ["beta", "gamma", "alpha"]


def test_rehearsal_reserve_is_the_last_item_and_about_ten_percent_of_the_budget() -> None:
    course = _course("alpha", "beta", "gamma")
    plan = build_plan(course, _draft(*(_assessment(t) for t in ("alpha", "beta", "gamma"))), 7, 3.0)
    assert plan.items[-1].topic_id == FINAL_REHEARSAL_ID
    assert plan.items[-1].hours == 2.0  # 10% of 21 hours, rounded to half hours


def test_plan_total_never_exceeds_the_budget_after_rounding() -> None:
    course = _course("alpha", "beta", "gamma", days_left=1, hours_per_day=3.0)
    draft = _draft(*(_assessment(t, hours=1.0) for t in ("alpha", "beta", "gamma")))
    plan = build_plan(course, draft, days_left=1, hours_per_day=3.0)
    assert plan.total_hours <= 3.0


def test_plan_days_stay_within_days_left_and_never_decrease() -> None:
    course = _course("a", "b", "c", days_left=2, hours_per_day=2.0)
    draft = _draft(_assessment("a", hours=3), _assessment("b", hours=3), _assessment("c", hours=3))
    plan = build_plan(course, draft, days_left=2, hours_per_day=2.0)
    days = [i.day for i in plan.items]
    assert all(1 <= d <= 2 for d in days)
    assert days == sorted(days)


def test_assign_days_places_each_item_on_the_day_it_starts() -> None:
    items = [_study("a", 2.0), _study("b", 2.0), _study("c", 2.0), _study("d", 2.0)]
    assert [i.day for i in assign_days(items, hours_per_day=3.0, days_left=7)] == [1, 1, 2, 3]


def test_assign_days_clamps_items_to_the_last_day() -> None:
    items = [_study("a", 2.0), _study("b", 2.0), _study("c", 2.0), _study("d", 2.0)]
    assert [i.day for i in assign_days(items, hours_per_day=3.0, days_left=2)] == [1, 1, 2, 2]


def _three_topic_plan() -> StudyPlan:
    return StudyPlan(
        items=[
            _study("a", 2.0),
            _study("b", 2.0),
            _study("c", 2.0),
            _study("d", 2.0),
            _rehearsal(1.0),
        ],
        days_left=7,
        hours_per_day=3.0,
        strategy="Стратегия.",
    )


def test_reviews_go_after_finished_topics_and_before_the_remaining_ones() -> None:
    plan = _three_topic_plan()
    draft = ReplanOutput(
        reviews=[
            ReviewDraft(topic_id="a", hours=1.0, focus="основы"),
            ReviewDraft(topic_id="b", hours=1.0, focus="основы"),
        ],
        note="Пересмотр после двух провалов.",
    )
    revised = revise_plan(
        plan, draft, failed_ids=["a", "b"], titles={"a": "Альфа", "b": "Бета"}, done_ids=["a", "b"]
    )
    order = [(i.topic_id, i.kind) for i in revised.items]
    assert order == [
        ("a", "study"),
        ("b", "study"),
        ("a", "review"),
        ("b", "review"),
        ("c", "study"),
        ("d", "study"),
        (FINAL_REHEARSAL_ID, "review"),
    ]


def test_revision_keeps_the_total_hours_and_shrinks_the_unstudied_topics() -> None:
    plan = _three_topic_plan()
    draft = ReplanOutput(
        reviews=[
            ReviewDraft(topic_id="a", hours=1.0, focus="f"),
            ReviewDraft(topic_id="b", hours=1.0, focus="f"),
        ],
        note="n",
    )
    revised = revise_plan(plan, draft, failed_ids=["a", "b"], titles={}, done_ids=["a", "b"])
    assert revised.total_hours == plan.total_hours
    remaining = [i.hours for i in revised.items if i.topic_id in {"c", "d"}]
    assert remaining == [1.0, 1.0]


def test_revision_increments_the_counter_and_appends_notes() -> None:
    plan = _three_topic_plan()
    first = revise_plan(
        plan,
        ReplanOutput(reviews=[], note="первая правка"),
        failed_ids=["a"],
        titles={"a": "Альфа"},
        done_ids=["a"],
    )
    second = revise_plan(
        first,
        ReplanOutput(reviews=[], note="вторая правка"),
        failed_ids=["b"],
        titles={"b": "Бета"},
        done_ids=["a", "b"],
    )
    assert (first.revision, second.revision) == (1, 2)
    assert second.revision_notes == ["первая правка", "вторая правка"]


def test_revision_keeps_the_final_rehearsal_last() -> None:
    revised = revise_plan(
        _three_topic_plan(),
        ReplanOutput(reviews=[ReviewDraft(topic_id="a", hours=2.5, focus="f")], note="n"),
        failed_ids=["a"],
        titles={"a": "Альфа"},
        done_ids=["a"],
    )
    assert revised.items[-1].topic_id == FINAL_REHEARSAL_ID


def test_review_without_a_model_draft_gets_a_default_block() -> None:
    revised = revise_plan(
        _three_topic_plan(),
        ReplanOutput(reviews=[], note="n"),
        failed_ids=["b"],
        titles={"b": "Бета"},
        done_ids=["a", "b"],
    )
    review = next(i for i in revised.items if i.kind == "review" and i.topic_id == "b")
    assert review.title == "Повторение: Бета"
    assert review.hours == 1.0
    assert review.note.startswith("Разобрать ошибки")


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ([], Difficulty.MEDIUM),
        ([8], Difficulty.ADVANCED),
        ([7, 8], Difficulty.ADVANCED),  # average exactly 7.5
        ([4, 4, 4], Difficulty.MEDIUM),  # average exactly 4.0
        ([3, 4, 4], Difficulty.BASIC),
        ([0, 0, 0, 9, 9, 9], Difficulty.ADVANCED),  # only the last three scores count
        ([9, 0, 0, 0], Difficulty.BASIC),
    ],
)
def test_first_question_difficulty_follows_the_recent_average(
    scores: list[int], expected: Difficulty
) -> None:
    assert target_difficulty(scores) is expected


@pytest.mark.parametrize(
    ("failed", "expected"),
    [
        (Difficulty.ADVANCED, Difficulty.MEDIUM),
        (Difficulty.MEDIUM, Difficulty.BASIC),
        (Difficulty.BASIC, Difficulty.BASIC),
    ],
)
def test_retry_is_one_level_easier_whatever_the_history(
    failed: Difficulty, expected: Difficulty
) -> None:
    assert target_difficulty([9, 9, 9], retry_of=failed) is expected


def test_pick_question_prefers_the_target_difficulty() -> None:
    pool = [
        _question("a", "базовый", Difficulty.BASIC),
        _question("a", "средний", Difficulty.MEDIUM),
        _question("a", "продвинутый", Difficulty.ADVANCED),
    ]
    picked = pick_question(pool, [], Difficulty.MEDIUM)
    assert picked is not None
    assert picked.text == "средний"


def test_pick_question_breaks_ties_towards_the_easier_question() -> None:
    pool = [
        _question("a", "продвинутый", Difficulty.ADVANCED),
        _question("a", "базовый", Difficulty.BASIC),
    ]
    picked = pick_question(pool, [], Difficulty.MEDIUM)
    assert picked is not None
    assert picked.difficulty is Difficulty.BASIC


def test_pick_question_takes_the_nearest_level_when_the_target_is_missing() -> None:
    pool = [_question("a", "продвинутый", Difficulty.ADVANCED)]
    picked = pick_question(pool, [], Difficulty.BASIC)
    assert picked is not None
    assert picked.difficulty is Difficulty.ADVANCED


def test_pick_question_never_returns_an_asked_question() -> None:
    first = _question("a", "первый", Difficulty.MEDIUM)
    second = _question("a", "второй", Difficulty.MEDIUM)
    picked = pick_question([first, second], [first.id], Difficulty.MEDIUM)
    assert picked is not None
    assert picked.id == second.id


def test_pick_question_returns_none_when_the_pool_is_exhausted() -> None:
    only = _question("a", "единственный")
    assert pick_question([only], [only.id], Difficulty.MEDIUM) is None
    assert pick_question([], [], Difficulty.MEDIUM) is None


def test_retry_after_a_basic_question_never_serves_a_harder_one() -> None:
    failed = _question("a", "провалено", Difficulty.BASIC)
    pool = [
        failed,
        _question("a", "средний", Difficulty.MEDIUM),
        _question("a", "продвинутый", Difficulty.ADVANCED),
    ]
    target = target_difficulty([], retry_of=failed.difficulty)
    # nothing at or below BASIC is left: None tells the graph to generate easier questions
    assert pick_question(pool, [failed.id], target, max_difficulty=failed.difficulty) is None
    easier = _question("a", "базовый 2", Difficulty.BASIC)
    picked = pick_question([*pool, easier], [failed.id], target, max_difficulty=failed.difficulty)
    assert picked == easier


def test_retry_prefers_one_level_easier_but_accepts_the_same_level() -> None:
    failed = _question("a", "провалено", Difficulty.ADVANCED)
    medium = _question("a", "средний", Difficulty.MEDIUM)
    same = _question("a", "продвинутый 2", Difficulty.ADVANCED)
    target = target_difficulty([], retry_of=failed.difficulty)
    cap = failed.difficulty
    assert pick_question([failed, same, medium], [failed.id], target, max_difficulty=cap) == medium
    assert pick_question([failed, same], [failed.id], target, max_difficulty=cap) == same


def test_topics_to_review_looks_only_at_the_trailing_failure_streak() -> None:
    results = [
        _result("a", passed=False),
        _result("b", passed=True),
        _result("c", passed=False),
        _result("d", passed=False),
    ]
    assert topics_to_review(results, [], streak=2) == ["c", "d"]
    assert topics_to_review(results, [], streak=1) == ["d"]
    assert topics_to_review(results, [], streak=4) == ["a", "c", "d"]
    assert topics_to_review(results, [], streak=0) == []


def test_topics_to_review_skips_passed_duplicate_and_already_reviewed_topics() -> None:
    results = [_result("c", passed=False), _result("c", passed=False), _result("d", passed=False)]
    assert topics_to_review(results, ["c"], streak=3) == ["d"]
    duplicates = [_result("x", passed=False), _result("x", passed=False)]
    assert topics_to_review(duplicates, [], streak=2) == ["x"]


def test_final_statuses_prefer_the_latest_visit_of_each_topic() -> None:
    results = [
        _result("a", passed=False),
        _result("b", passed=True),
        _result("a", passed=True, is_review=True),
    ]
    latest = final_statuses(results)
    assert set(latest) == {"a", "b"}
    assert latest["a"].status is TopicStatus.PASSED
    assert latest["a"].is_review


def _ranked_course_and_plan() -> tuple[Course, StudyPlan]:
    course = _course("a", "b", "c", "d")
    draft = _draft(
        _assessment("a", importance=5),
        _assessment("b", importance=3),
        _assessment("c", importance=4),
        _assessment("d", importance=2),
    )
    return course, build_plan(course, draft, 7, 3.0)


def test_weak_topics_are_chosen_first_and_come_back_in_plan_order() -> None:
    course, plan = _ranked_course_and_plan()
    results = [
        _result("a", passed=True),
        _result("b", passed=False),
        _result("c", passed=True),
        _result("d", passed=False),
    ]
    assert select_ticket_topics(course, plan, results, size=2) == ["b", "d"]


def test_among_weak_topics_the_more_important_one_wins_when_space_is_short() -> None:
    course, plan = _ranked_course_and_plan()
    results = [_result("b", passed=False), _result("d", passed=False)]
    assert select_ticket_topics(course, plan, results, size=1) == ["b"]


def test_without_failures_the_most_important_topics_are_chosen() -> None:
    course, plan = _ranked_course_and_plan()
    results = [_result(t, passed=True) for t in ("a", "b", "c", "d")]
    assert select_ticket_topics(course, plan, results, size=2) == ["a", "c"]


def test_ticket_size_is_respected() -> None:
    course, plan = _ranked_course_and_plan()
    assert len(select_ticket_topics(course, plan, [], size=3)) == 3


def test_topics_are_reused_when_the_course_is_smaller_than_the_ticket() -> None:
    course = _course("a", "b")
    plan = build_plan(course, _draft(_assessment("a"), _assessment("b")), 7, 3.0)
    chosen = select_ticket_topics(course, plan, [_result("a", passed=True)], size=5)
    assert len(chosen) == 5
    assert set(chosen) == {"a", "b"}


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        (1, [Difficulty.MEDIUM]),
        (2, [Difficulty.BASIC, Difficulty.ADVANCED]),
        (3, [Difficulty.BASIC, Difficulty.MEDIUM, Difficulty.ADVANCED]),
        (4, [Difficulty.BASIC, Difficulty.MEDIUM, Difficulty.MEDIUM, Difficulty.ADVANCED]),
        (
            5,
            [
                Difficulty.BASIC,
                Difficulty.MEDIUM,
                Difficulty.MEDIUM,
                Difficulty.MEDIUM,
                Difficulty.ADVANCED,
            ],
        ),
    ],
)
def test_ticket_shape_warms_up_then_finishes_advanced(
    size: int, expected: list[Difficulty]
) -> None:
    assert ticket_difficulties(size) == expected


def test_ticket_shape_has_the_requested_length_for_larger_tickets() -> None:
    shape = ticket_difficulties(7)
    assert len(shape) == 7
    assert shape[0] is Difficulty.BASIC
    assert shape[-1] is Difficulty.ADVANCED
