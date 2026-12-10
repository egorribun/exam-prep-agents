from __future__ import annotations

from typing import TYPE_CHECKING

from exam_prep import prompts
from exam_prep.llm.base import dumps
from exam_prep.logic import build_plan, revise_plan
from exam_prep.models import PlannerOutput, ReplanOutput

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from exam_prep.llm.base import LLMClient
    from exam_prep.models import Course, StudyPlan, TopicResult


class Planner:
    name = "planner"

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def make_plan(
        self, course: Course, *, days_left: int | None = None, hours_per_day: float | None = None
    ) -> StudyPlan:
        days = days_left or course.days_left
        per_day = hours_per_day or course.hours_per_day
        topics = [t.model_dump() for t in course.topics]
        user = (
            f"<course>{course.name}</course>\n"
            f"<days_left>{days}</days_left>\n"
            f"<hours_per_day>{per_day}</hours_per_day>\n"
            f"<budget_hours>{round(days * per_day * 0.9, 1)}</budget_hours>\n"
            f"<topics>{dumps(topics)}</topics>"
        )
        draft = self.llm.structured(
            agent="planner",
            system=prompts.PLANNER,
            user=user,
            schema=PlannerOutput,
            temperature=0.2,
        )
        return build_plan(course, draft, days, per_day)

    def revise(
        self,
        plan: StudyPlan,
        course: Course,
        *,
        failed: Sequence[TopicResult],
        done_ids: Iterable[str],
    ) -> StudyPlan:
        done = list(done_ids)
        remaining = sum(i.hours for i in plan.items if i.kind == "study" and i.topic_id not in done)
        mistakes = [
            {
                "topic": r.title,
                "questions": [a.question.text for a in r.attempts],
                "missing": [p for a in r.attempts for p in a.evaluation.missing_points][:6],
            }
            for r in failed
        ]
        user = (
            f"<failed>{dumps([{'id': r.topic_id, 'title': r.title} for r in failed])}</failed>\n"
            f"<mistakes>{dumps(mistakes)}</mistakes>\n"
            f"<remaining_hours>{remaining}</remaining_hours>"
        )
        draft = self.llm.structured(
            agent="replanner",
            system=prompts.REPLANNER,
            user=user,
            schema=ReplanOutput,
            temperature=0.2,
        )
        return revise_plan(
            plan,
            draft,
            failed_ids=[r.topic_id for r in failed],
            titles={t.id: t.title for t in course.topics},
            done_ids=done,
        )
