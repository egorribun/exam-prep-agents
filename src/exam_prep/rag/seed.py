from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from exam_prep.agents.tickets import load_tickets, tickets_to_past_questions
from exam_prep.config import data_path
from exam_prep.rag.embeddings import create_embedder
from exam_prep.rag.store import QuestionBank

if TYPE_CHECKING:
    from pathlib import Path

    from exam_prep.config import Settings
    from exam_prep.models import Course

log = logging.getLogger(__name__)

DEFAULT_TICKETS = ("past_exams", "tickets.json")


def default_tickets_path() -> Path:
    return data_path(*DEFAULT_TICKETS)


def seed_bank(bank: QuestionBank, course: Course, tickets_path: Path, *, recreate: bool) -> int:
    tickets = load_tickets(tickets_path)
    bank.ensure_collection(recreate=recreate)
    return bank.upsert(tickets_to_past_questions(tickets, course))


def prepare_bank(settings: Settings, course: Course) -> tuple[QuestionBank | None, str]:
    if not settings.rag_enabled:
        return None, "RAG выключен (EXAM_PREP_RAG_ENABLED=false)"
    try:
        bank = QuestionBank.from_settings(settings, create_embedder(settings))
        bank.check_vector_size()
        if bank.count() == 0:
            path = default_tickets_path()
            if not path.exists():
                return None, f"RAG: база пуста и нет файла билетов {path}"
            seeded = seed_bank(bank, course, path, recreate=False)
            log.info("Qdrant: проиндексировано %d вопросов из %s", seeded, path)
        return bank, f"RAG: {bank.count()} вопросов прошлых экзаменов в «{bank.collection}»"
    except Exception as exc:  # RAG is optional: continue without it, but say why
        return None, f"RAG недоступен ({type(exc).__name__}: {exc}); вопросы без примеров"
