from __future__ import annotations

import math
from typing import TYPE_CHECKING

from exam_prep.models import (
    Difficulty,
    PlanItem,
    StudyPlan,
    TopicResult,
    TopicStatus,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from exam_prep.models import Course, PlannerOutput, Question, ReplanOutput

FINAL_REHEARSAL_ID = "final_rehearsal"
FINAL_REHEARSAL_SHARE = 0.1
MIN_TOPIC_HOURS = 0.5


def _round_half(x: float) -> float:
    return max(MIN_TOPIC_HOURS, round(x * 2) / 2)


def _fit_to_budget(items: list[PlanItem], budget: float) -> list[PlanItem]:
    items = list(items)
    while sum(i.hours for i in items) > budget + 1e-9:
        trimmable = [k for k, i in enumerate(items) if i.hours > MIN_TOPIC_HOURS]
        if not trimmable:
            break
        k = max(trimmable, key=lambda idx: items[idx].hours)
        items[k] = items[k].model_copy(update={"hours": items[k].hours - 0.5})
    return items


def assign_days(items: Sequence[PlanItem], hours_per_day: float, days_left: int) -> list[PlanItem]:
    out: list[PlanItem] = []
    elapsed = 0.0
    for item in items:
        day = min(days_left, int(elapsed // hours_per_day) + 1)
        out.append(item.model_copy(update={"day": day}))
        elapsed += item.hours
    return out


def build_plan(
    course: Course, draft: PlannerOutput, days_left: int, hours_per_day: float
) -> StudyPlan:
    by_id = {a.topic_id: a for a in draft.assessments}
    known = [by_id[t.id] for t in course.topics if t.id in by_id]
    default_hours = sum(a.hours for a in known) / len(known) if known else 1.0

    raw: list[tuple[int, PlanItem]] = []
    for index, topic in enumerate(course.topics):
        a = by_id.get(topic.id)
        raw.append(
            (
                index,
                PlanItem(
                    topic_id=topic.id,
                    title=topic.title,
                    complexity=a.complexity if a else 3,
                    importance=a.importance if a else 3,
                    hours=a.hours if a else default_hours,
                    note=a.rationale if a else "Оценка по умолчанию: тема не была оценена.",
                ),
            )
        )
    raw.sort(key=lambda pair: (-pair[1].importance, pair[0]))

    budget = days_left * hours_per_day
    reserve = _round_half(budget * FINAL_REHEARSAL_SHARE)
    study_budget = max(budget - reserve, MIN_TOPIC_HOURS * len(raw))
    weights = sum(item.hours for _, item in raw) or 1.0
    items = _fit_to_budget(
        [
            item.model_copy(update={"hours": _round_half(item.hours * study_budget / weights)})
            for _, item in raw
        ],
        study_budget,
    )
    items.append(
        PlanItem(
            topic_id=FINAL_REHEARSAL_ID,
            title="Пробный экзаменационный билет и итоговое повторение",
            kind="review",
            hours=reserve,
            note="Резерв времени под итоговый билет из 5 вопросов.",
        )
    )
    plan = StudyPlan(
        items=assign_days(items, hours_per_day, days_left),
        days_left=days_left,
        hours_per_day=hours_per_day,
        strategy=draft.strategy,
    )
    return plan.model_copy(update={"warnings": budget_warnings(plan)})


def revise_plan(
    plan: StudyPlan,
    draft: ReplanOutput,
    *,
    failed_ids: Sequence[str],
    titles: dict[str, str],
    done_ids: Iterable[str],
) -> StudyPlan:
    done = set(done_ids)
    drafts = {r.topic_id: r for r in draft.reviews if r.topic_id in failed_ids}
    reviews = [
        PlanItem(
            topic_id=tid,
            title=f"Повторение: {titles.get(tid, tid)}",
            kind="review",
            hours=_round_half(drafts[tid].hours if tid in drafts else 1.0),
            note=drafts[tid].focus if tid in drafts else "Разобрать ошибки и базовые понятия.",
        )
        for tid in failed_ids
    ]
    head = [
        i for i in plan.items if (i.kind == "study" and i.topic_id in done) or i.kind == "review"
    ]
    head = [i for i in head if i.topic_id != FINAL_REHEARSAL_ID]
    tail = [i for i in plan.items if i.kind == "study" and i.topic_id not in done]
    rehearsal = [i for i in plan.items if i.topic_id == FINAL_REHEARSAL_ID]

    extra = sum(r.hours for r in reviews)
    tail_hours = sum(i.hours for i in tail)
    if tail and tail_hours > 0:
        spare = max(0.0, tail_hours - MIN_TOPIC_HOURS * len(tail))
        cut = min(extra, spare)
        tail = [
            i.model_copy(update={"hours": _round_half(i.hours - cut * i.hours / tail_hours)})
            for i in tail
        ]

    budget = plan.days_left * plan.hours_per_day
    fixed = sum(i.hours for i in head) + sum(i.hours for i in rehearsal)
    flexible = _fit_to_budget([*reviews, *tail], budget - fixed)
    reviews, tail = flexible[: len(reviews)], flexible[len(reviews) :]
    items = assign_days([*head, *reviews, *tail, *rehearsal], plan.hours_per_day, plan.days_left)
    revised = plan.model_copy(
        update={
            "items": items,
            "revision": plan.revision + 1,
            "revision_notes": [*plan.revision_notes, draft.note],
        }
    )
    return revised.model_copy(update={"warnings": budget_warnings(revised)})


def budget_warnings(plan: StudyPlan) -> list[str]:
    budget = plan.days_left * plan.hours_per_day
    if plan.total_hours <= budget + 1e-9:
        return []
    return [
        f"Времени мало: минимум {MIN_TOPIC_HOURS:g} ч на тему даёт {plan.total_hours:g} ч "
        f"при бюджете {budget:g} ч. Добавьте дней или часов в день, либо сократите список тем."
    ]


def target_difficulty(
    previous_scores: Sequence[int], *, retry_of: Difficulty | None = None
) -> Difficulty:
    if retry_of is not None:
        return retry_of.easier()
    if not previous_scores:
        return Difficulty.MEDIUM
    recent = previous_scores[-3:]
    avg = sum(recent) / len(recent)
    if avg >= 7.5:
        return Difficulty.ADVANCED
    if avg >= 4.0:
        return Difficulty.MEDIUM
    return Difficulty.BASIC


def pick_question(
    pool: Sequence[Question],
    asked_ids: Iterable[str],
    target: Difficulty,
    *,
    max_difficulty: Difficulty | None = None,
) -> Question | None:
    """Unasked question closest to ``target``, never harder than ``max_difficulty``, or ``None``."""
    asked = set(asked_ids)
    order = list(Difficulty)
    candidates = [
        q
        for q in pool
        if q.id not in asked
        and (max_difficulty is None or order.index(q.difficulty) <= order.index(max_difficulty))
    ]
    if not candidates:
        return None

    def distance(q: Question) -> tuple[int, int]:
        delta = order.index(q.difficulty) - order.index(target)
        return (abs(delta), 0 if delta <= 0 else 1)

    return min(candidates, key=distance)


def topics_to_review(
    results: Sequence[TopicResult], already_reviewed: Iterable[str], streak: int
) -> list[str]:
    """Failed topics of the current streak. Each topic is re-queued only once, so the graph ends."""
    reviewed = set(already_reviewed)
    tail = list(results)[-streak:] if streak > 0 else []
    out: list[str] = []
    for r in tail:
        if r.status is TopicStatus.NEEDS_REVIEW and r.topic_id not in {*reviewed, *out}:
            out.append(r.topic_id)
    return out


def final_statuses(results: Sequence[TopicResult]) -> dict[str, TopicResult]:
    latest: dict[str, TopicResult] = {}
    for r in results:
        latest[r.topic_id] = r
    return latest


def select_ticket_topics(
    course: Course, plan: StudyPlan, results: Sequence[TopicResult], size: int
) -> list[str]:
    latest = final_statuses(results)
    order = {tid: i for i, tid in enumerate(plan.study_order())}
    importance = {i.topic_id: i.importance for i in plan.items if i.kind == "study"}
    topic_ids = [t.id for t in course.topics]

    def priority(tid: str) -> tuple[int, int, int]:
        weak = latest.get(tid) is not None and latest[tid].status is TopicStatus.NEEDS_REVIEW
        return (0 if weak else 1, -importance.get(tid, 3), order.get(tid, 0))

    ranked = sorted(topic_ids, key=priority)
    if len(ranked) >= size:
        chosen = ranked[:size]
        return sorted(chosen, key=lambda tid: order.get(tid, 0))
    reps = math.ceil(size / len(ranked))
    return (ranked * reps)[:size]


def ticket_difficulties(size: int) -> list[Difficulty]:
    if size <= 1:
        return [Difficulty.MEDIUM][:size]
    middle = [Difficulty.MEDIUM] * max(0, size - 3)
    shape = [Difficulty.BASIC, *middle, Difficulty.MEDIUM, Difficulty.ADVANCED]
    return shape[:size] if size >= 3 else [Difficulty.BASIC, Difficulty.ADVANCED][:size]
