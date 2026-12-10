from __future__ import annotations

from typing import TYPE_CHECKING

from exam_prep import prompts
from exam_prep.models import StudentLevel

if TYPE_CHECKING:
    from collections.abc import Sequence

    from exam_prep.llm.base import LLMClient
    from exam_prep.models import Explanation, Question, Topic

_TEMPERATURE = {StudentLevel.WEAK: 0.9, StudentLevel.MEDIUM: 0.7, StudentLevel.STRONG: 0.4}


class Student:
    name = "student"

    def __init__(self, llm: LLMClient, level: StudentLevel, *, course: str) -> None:
        self.llm = llm
        self.level = level
        self.system = prompts.STUDENT.format(
            course=course, level=level.value, persona=prompts.STUDENT_PERSONAS[level.value]
        )

    def answer(self, topic: Topic, question: Question, notes: Sequence[Explanation] = ()) -> str:
        parts = [
            f"<level>{self.level.value}</level>",
            f"<topic>{topic.title}</topic>",
            f"<studied>{len(notes)}</studied>",
        ]
        if notes:
            conspect = "\n".join(
                f"- {n.summary} Главное: {'; '.join(n.key_takeaways)}" for n in notes
            )
            parts.append(f"<notes>Конспект объяснения репетитора:\n{conspect}</notes>")
        parts.append(f"<question>{question.text}</question>")
        parts.append("Ответь на вопрос экзаменатора.")
        return self.llm.text(
            agent="student",
            system=self.system,
            user="\n".join(parts),
            temperature=_TEMPERATURE[self.level],
        )
