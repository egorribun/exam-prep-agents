"""``*Draft``/``*Output``: what the LLM returns, kept small and flat for a 9B model."""

from __future__ import annotations

import hashlib
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Score = Annotated[int, Field(ge=0, le=10, description="Оценка от 0 до 10")]
Level = Annotated[int, Field(ge=1, le=5)]


class Difficulty(StrEnum):
    BASIC = "basic"
    MEDIUM = "medium"
    ADVANCED = "advanced"

    @property
    def label(self) -> str:
        return {"basic": "базовый", "medium": "средний", "advanced": "продвинутый"}[self.value]

    def easier(self) -> Difficulty:
        order = list(Difficulty)
        return order[max(0, order.index(self) - 1)]


class StudentLevel(StrEnum):
    WEAK = "weak"
    MEDIUM = "medium"
    STRONG = "strong"

    @property
    def label(self) -> str:
        return {"weak": "слабый", "medium": "средний", "strong": "сильный"}[self.value]


class TopicStatus(StrEnum):
    PASSED = "passed"
    NEEDS_REVIEW = "needs_review"

    @property
    def label(self) -> str:
        return {"passed": "сдана", "needs_review": "требует повторения"}[self.value]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class Topic(_Frozen):
    id: str
    title: str
    description: str = ""


class Course(_Frozen):
    name: str
    days_left: int = Field(default=7, ge=1)
    hours_per_day: float = Field(default=3.0, gt=0, le=16)
    topics: list[Topic] = Field(min_length=1)

    @field_validator("topics")
    @classmethod
    def _unique_ids(cls, topics: list[Topic]) -> list[Topic]:
        ids = [t.id for t in topics]
        if len(ids) != len(set(ids)):
            raise ValueError("topic ids must be unique")
        return topics

    def topic(self, topic_id: str) -> Topic:
        for t in self.topics:
            if t.id == topic_id:
                return t
        raise KeyError(topic_id)


class TopicAssessmentDraft(BaseModel):
    topic_id: str
    complexity: Level = Field(description="Сложность темы 1-5")
    importance: Level = Field(description="Важность темы для экзамена 1-5")
    hours: float = Field(gt=0, description="Сколько часов выделить на тему")
    rationale: str = Field(description="Короткое обоснование, 1 предложение")


class PlannerOutput(BaseModel):
    assessments: list[TopicAssessmentDraft]
    strategy: str = Field(description="Общая стратегия подготовки, 2-3 предложения")


class ReviewDraft(BaseModel):
    topic_id: str
    hours: float = Field(gt=0)
    focus: str = Field(description="На чём сфокусировать повторение, 1 предложение")


class ReplanOutput(BaseModel):
    reviews: list[ReviewDraft]
    note: str = Field(description="Почему и как изменён план, 1-2 предложения")


class PlanItem(_Frozen):
    topic_id: str
    title: str
    kind: Literal["study", "review"] = "study"
    complexity: int = 3
    importance: int = 3
    hours: float
    day: int = 1
    note: str = ""


class StudyPlan(_Frozen):
    items: list[PlanItem]
    days_left: int
    hours_per_day: float
    strategy: str = ""
    revision: int = 0
    revision_notes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @property
    def total_hours(self) -> float:
        return round(sum(i.hours for i in self.items), 1)

    def study_order(self) -> list[str]:
        return [i.topic_id for i in self.items if i.kind == "study"]

    def item(self, topic_id: str) -> PlanItem | None:
        return next((i for i in self.items if i.topic_id == topic_id and i.kind == "study"), None)


class QuestionDraft(BaseModel):
    text: str = Field(description="Формулировка вопроса")
    difficulty: Difficulty
    expected_points: list[str] = Field(
        min_length=1, max_length=6, description="Ключевые пункты, которые должны быть в ответе"
    )


class QuestionSetOutput(BaseModel):
    questions: list[QuestionDraft] = Field(min_length=3, max_length=5)

    @model_validator(mode="after")
    def _all_three_levels(self) -> QuestionSetOutput:
        missing = [d.value for d in Difficulty if d not in {q.difficulty for q in self.questions}]
        if missing:
            raise ValueError(
                "нужны вопросы всех трёх уровней сложности: basic, medium и advanced; "
                f"нет уровня: {', '.join(missing)}"
            )
        return self


class Question(_Frozen):
    id: str
    topic_id: str
    text: str
    difficulty: Difficulty
    expected_points: list[str]
    based_on: list[str] = Field(default_factory=list, description="id вопросов из RAG")

    @staticmethod
    def make_id(topic_id: str, text: str) -> str:
        digest = hashlib.sha1(f"{topic_id}:{text}".encode()).hexdigest()[:10]
        return f"{topic_id}-{digest}"


class PastQuestion(_Frozen):
    id: str
    topic_id: str
    topic_title: str
    text: str
    difficulty: Difficulty
    ticket: int | None = None
    score: float | None = None


class Evaluation(BaseModel):
    score: Score
    feedback: str = Field(description="Краткая обратная связь студенту, 1-3 предложения")
    correct_points: list[str] = Field(default_factory=list)
    missing_points: list[str] = Field(default_factory=list)


class Explanation(BaseModel):
    summary: str = Field(description="Простое объяснение темы своими словами")
    analogy: str = Field(description="Аналогия из повседневной жизни")
    examples: list[str] = Field(min_length=1, max_length=3)
    mnemonic: str = Field(description="Мнемоника или запоминалка")
    key_takeaways: list[str] = Field(min_length=1, max_length=5)


class Attempt(_Frozen):
    number: int
    question: Question
    answer: str
    evaluation: Evaluation
    explanation: Explanation | None = None


class TopicResult(_Frozen):
    topic_id: str
    title: str
    status: TopicStatus
    attempts: list[Attempt]
    is_review: bool = False

    @property
    def best_score(self) -> int:
        return max(a.evaluation.score for a in self.attempts)

    @property
    def last_score(self) -> int:
        return self.attempts[-1].evaluation.score


class TicketQuestionDraft(BaseModel):
    topic_id: str
    text: str
    difficulty: Difficulty


class TicketDraftOutput(BaseModel):
    questions: list[TicketQuestionDraft]


class ExamTicket(_Frozen):
    number: int
    questions: list[Question]


class TicketAnswer(_Frozen):
    question: Question
    answer: str
    evaluation: Evaluation


class FinalGrade(_Frozen):
    average: float
    grade: int = Field(ge=2, le=5)
    label: str

    @classmethod
    def from_average(cls, average: float) -> FinalGrade:
        average = round(average, 2)
        if average >= 8.5:
            grade, label = 5, "отлично"
        elif average >= 7.0:
            grade, label = 4, "хорошо"
        elif average >= 5.0:
            grade, label = 3, "удовлетворительно"
        else:
            grade, label = 2, "неудовлетворительно"
        return cls(average=average, grade=grade, label=label)


class TicketResult(_Frozen):
    ticket: ExamTicket
    answers: list[TicketAnswer]
    grade: FinalGrade
