from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from exam_prep import prompts
from exam_prep.llm.base import clean_question_text, dumps
from exam_prep.models import Difficulty, PastQuestion, Question, QuestionSetOutput

if TYPE_CHECKING:
    from collections.abc import Sequence

    from exam_prep.llm.base import LLMClient
    from exam_prep.models import Topic
    from exam_prep.rag.store import QuestionBank

log = logging.getLogger(__name__)


class Questioner:
    name = "questioner"

    def __init__(
        self,
        llm: LLMClient,
        *,
        bank: QuestionBank | None = None,
        count: int = 4,
        rag_top_k: int = 3,
    ) -> None:
        self.llm = llm
        self.bank = bank
        self.count = count
        self.rag_top_k = rag_top_k
        self.last_retrieved: list[PastQuestion] = []

    def retrieve(self, topic: Topic, avoid: Sequence[str] = ()) -> list[PastQuestion]:
        if self.bank is None:
            return []
        try:
            return self.bank.similar(
                f"{topic.title}. {topic.description}",
                topic_id=topic.id,
                limit=self.rag_top_k,
                exclude_texts=avoid,
            )
        except Exception as exc:  # vector DB is an enhancement, never a hard dependency
            log.warning("RAG недоступен (%s), генерирую вопросы без примеров", exc)
            return []

    def generate(self, topic: Topic, *, avoid: Sequence[str] = ()) -> list[Question]:
        past = self.retrieve(topic, avoid)
        self.last_retrieved = past
        parts = [
            f"<topic>{dumps(topic.model_dump())}</topic>",
            f"<count>{self.count}</count>",
        ]
        if past:
            examples = [{"text": p.text, "difficulty": p.difficulty.value} for p in past]
            parts.append(f"<past_questions>{dumps(examples)}</past_questions>")
        if avoid:
            parts.append(f"<avoid>{dumps(list(avoid))}</avoid>")
        out = self.llm.structured(
            agent="questioner",
            system=prompts.QUESTIONER,
            user="\n".join(parts),
            schema=QuestionSetOutput,
            temperature=0.7,
        )
        seen = {a.strip().lower() for a in avoid}
        questions: list[Question] = []
        for draft in out.questions:
            text = clean_question_text(draft.text)
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            questions.append(
                Question(
                    id=Question.make_id(topic.id, text),
                    topic_id=topic.id,
                    text=text,
                    difficulty=draft.difficulty,
                    expected_points=draft.expected_points,
                    based_on=[p.id for p in past],
                )
            )
        return questions

    @staticmethod
    def difficulty_mix(questions: Sequence[Question]) -> dict[Difficulty, int]:
        mix = dict.fromkeys(Difficulty, 0)
        for q in questions:
            mix[q.difficulty] += 1
        return mix
