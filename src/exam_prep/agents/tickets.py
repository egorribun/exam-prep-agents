from __future__ import annotations

import json
from typing import TYPE_CHECKING

from exam_prep import prompts
from exam_prep.llm.base import LLMError, clean_question_text, dumps
from exam_prep.logic import ticket_difficulties
from exam_prep.models import Difficulty, ExamTicket, PastQuestion, Question, TicketDraftOutput

if TYPE_CHECKING:
    from pathlib import Path

    from exam_prep.llm.base import LLMClient
    from exam_prep.models import Course


_MAX_ROUNDS = 3


class TicketGenerator:
    """Code assigns topics and difficulties round-robin; the LLM only writes the texts."""

    name = "ticket_generator"

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    @staticmethod
    def plan_slots(course: Course, variants: int, size: int) -> list[list[tuple[str, Difficulty]]]:
        ids = [t.id for t in course.topics]
        shape = ticket_difficulties(size)
        tickets: list[list[tuple[str, Difficulty]]] = []
        cursor = 0
        for v in range(variants):
            chosen: list[str] = []
            while len(chosen) < size:
                tid = ids[cursor % len(ids)]
                cursor += 1
                if tid not in chosen or len(set(chosen)) == len(ids):
                    chosen.append(tid)
            rotated = shape[v % len(shape) :] + shape[: v % len(shape)]
            tickets.append(list(zip(chosen, rotated, strict=True)))
        return tickets

    def generate(self, course: Course, *, variants: int = 8, size: int = 5) -> list[ExamTicket]:
        titles = {t.id: t.title for t in course.topics}
        used: dict[str, list[str]] = {}
        tickets: list[ExamTicket] = []
        system = prompts.TICKET_GENERATOR.format(course=course.name)
        for number, slots in enumerate(self.plan_slots(course, variants, size), start=1):
            slot_payload = [
                {"topic_id": tid, "title": titles[tid], "difficulty": diff.value}
                for tid, diff in slots
            ]
            avoid = [text for tid, _ in slots for text in used.get(tid, [])]
            filled: list[Question | None] = [None] * len(slots)
            for _ in range(_MAX_ROUNDS):  # a small model may return fewer questions than asked
                missing = [i for i, q in enumerate(filled) if q is None]
                if not missing:
                    break
                user = (
                    f"<ticket>{number}</ticket>\n"
                    f"<slots>{dumps([slot_payload[i] for i in missing])}</slots>\n"
                    f"<avoid>{dumps(avoid)}</avoid>"
                )
                draft = self.llm.structured(
                    agent="ticket_generator",
                    system=system,
                    user=user,
                    schema=TicketDraftOutput,
                    temperature=0.8,
                )
                for i, q in zip(missing, draft.questions, strict=False):
                    text = clean_question_text(q.text)
                    if not text:
                        continue
                    tid, diff = slots[i]
                    # trust the slot, not the model, for topic and difficulty
                    filled[i] = Question(
                        id=Question.make_id(tid, text),
                        topic_id=tid,
                        text=text,
                        difficulty=diff,
                        expected_points=[],
                    )
            questions = [q for q in filled if q is not None]
            if len(questions) != len(slots):
                raise LLMError(
                    f"ticket {number}: got {len(questions)} of {len(slots)} questions "
                    f"after {_MAX_ROUNDS} rounds"
                )
            for done in questions:
                used.setdefault(done.topic_id, []).append(done.text)
            tickets.append(ExamTicket(number=number, questions=questions))
        return tickets


def tickets_to_past_questions(tickets: list[ExamTicket], course: Course) -> list[PastQuestion]:
    titles = {t.id: t.title for t in course.topics}
    return [
        PastQuestion(
            id=q.id,
            topic_id=q.topic_id,
            topic_title=titles.get(q.topic_id, q.topic_id),
            text=q.text,
            difficulty=q.difficulty,
            ticket=ticket.number,
        )
        for ticket in tickets
        for q in ticket.questions
    ]


def save_tickets(tickets: list[ExamTicket], course: Course, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "course": course.name,
        "tickets": [
            t.model_dump(
                mode="json", exclude={"questions": {"__all__": {"expected_points", "based_on"}}}
            )
            for t in tickets
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_tickets(path: Path) -> list[ExamTicket]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        ExamTicket(
            number=t["number"],
            questions=[
                Question.model_validate({"expected_points": [], **q}) for q in t["questions"]
            ],
        )
        for t in data["tickets"]
    ]


def tickets_markdown(tickets: list[ExamTicket], course: Course) -> str:
    titles = {t.id: t.title for t in course.topics}
    lines = [f"# Экзаменационные билеты — {course.name}", ""]
    for ticket in tickets:
        lines += [f"## Билет №{ticket.number}", ""]
        for i, q in enumerate(ticket.questions, start=1):
            lines.append(f"{i}. {q.text}  ")
            lines.append(f"   _Тема: {titles.get(q.topic_id, q.topic_id)} · {q.difficulty.label}_")
        lines.append("")
    return "\n".join(lines)
