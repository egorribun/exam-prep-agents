from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
from qdrant_client import QdrantClient, models

from exam_prep.agents.tickets import TicketGenerator, save_tickets, tickets_to_past_questions
from exam_prep.config import Settings
from exam_prep.llm import MockLLM
from exam_prep.models import Difficulty, PastQuestion, Question
from exam_prep.rag import seed as seed_module
from exam_prep.rag import store as store_module
from exam_prep.rag.embeddings import HashingEmbedder, OpenAIEmbedder, create_embedder
from exam_prep.rag.seed import prepare_bank, seed_bank
from exam_prep.rag.store import QuestionBank, make_qdrant_client

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from conftest import FakeOpenAIState
    from exam_prep.models import Course


def _past(topic_id: str, text: str, difficulty: Difficulty = Difficulty.MEDIUM) -> PastQuestion:
    return PastQuestion(
        id=Question.make_id(topic_id, text),
        topic_id=topic_id,
        topic_title=topic_id.capitalize(),
        text=text,
        difficulty=difficulty,
        ticket=1,
    )


PAST = [
    _past("alpha", "Что такое self-attention и зачем нужен multi-head attention?"),
    _past("alpha", "Опишите позиционное кодирование в трансформере."),
    _past("beta", "Как работает BPE токенизация и что такое OOV?"),
    _past("beta", "Что такое косинусная близость эмбеддингов?", Difficulty.BASIC),
]


def _bank(name: str = "past_questions") -> QuestionBank:
    return QuestionBank(make_qdrant_client(":memory:"), HashingEmbedder(), name)


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _write_tickets(path: Path, course: Course, variants: int = 2) -> int:
    tickets = TicketGenerator(MockLLM()).generate(course, variants=variants, size=3)
    save_tickets(tickets, course, path)
    return sum(len(t.questions) for t in tickets)


def test_hashing_embedder_is_deterministic_across_instances() -> None:
    assert HashingEmbedder().embed_query("Токенизация BPE") == (
        HashingEmbedder().embed_query("Токенизация BPE")
    )


def test_hashing_embedder_returns_unit_length_vectors_of_the_configured_size() -> None:
    vector = HashingEmbedder(dim=64).embed_query("RAG и векторные базы данных")
    assert len(vector) == 64
    assert math.sqrt(_dot(vector, vector)) == pytest.approx(1.0)


def test_hashing_embedder_ranks_related_texts_above_unrelated_ones() -> None:
    embedder = HashingEmbedder()
    query = embedder.embed_query("механизм self-attention в трансформере")
    related, unrelated = embedder.embed_documents(
        ["self-attention: механизм внимания в трансформере", "Рецепт борща со свёклой"]
    )
    assert _dot(query, related) > _dot(query, unrelated)


def test_documents_and_queries_are_embedded_the_same_way() -> None:
    embedder = HashingEmbedder()
    assert embedder.embed_documents(["текст"])[0] == embedder.embed_query("текст")


def test_upsert_then_count_and_reupsert_is_idempotent() -> None:
    bank = _bank()
    assert bank.count() == 0
    assert bank.upsert(PAST) == 4
    assert bank.count() == 4
    bank.upsert(PAST)
    assert bank.count() == 4


def test_upsert_of_nothing_does_not_create_the_collection() -> None:
    bank = _bank()
    assert bank.upsert([]) == 0
    assert not bank.client.collection_exists(bank.collection)


def test_recreating_the_collection_drops_its_points() -> None:
    bank = _bank()
    bank.upsert(PAST)
    bank.ensure_collection(recreate=True)
    assert bank.count() == 0


def test_similar_restricts_results_to_the_requested_topic() -> None:
    bank = _bank()
    bank.upsert(PAST)
    found = bank.similar("токенизация BPE словарь", topic_id="beta", limit=5)
    assert found
    assert all(p.topic_id == "beta" for p in found)


def test_similar_respects_the_limit_and_reports_scores_best_first() -> None:
    bank = _bank()
    bank.upsert(PAST)
    found = bank.similar("трансформер внимание", limit=2)
    assert len(found) == 2
    assert all(p.score is not None for p in found)
    assert found[0].score is not None
    assert found[1].score is not None
    assert found[0].score >= found[1].score


def test_similar_excludes_given_texts_case_insensitively() -> None:
    bank = _bank()
    bank.upsert(PAST)
    found = bank.similar(
        "self-attention",
        topic_id="alpha",
        limit=5,
        exclude_texts=[PAST[0].text.upper() + "  "],
    )
    texts = [p.text for p in found]
    assert PAST[0].text not in texts
    assert PAST[1].text in texts


def test_similar_falls_back_to_global_search_for_an_unknown_topic() -> None:
    bank = _bank()
    bank.upsert(PAST)
    found = bank.similar("BPE токенизация", topic_id="unknown-topic", limit=3)
    assert found
    assert {p.topic_id for p in found} <= {"alpha", "beta"}


def test_similar_returns_nothing_when_the_collection_is_missing() -> None:
    assert _bank().similar("что угодно") == []


def test_similar_returns_nothing_when_the_collection_is_empty() -> None:
    bank = _bank()
    bank.ensure_collection()
    assert bank.similar("что угодно", topic_id="alpha") == []


def test_question_bank_from_settings_uses_the_configured_collection(settings: Settings) -> None:
    configured = settings.model_copy(update={"qdrant_collection": "mine"})
    bank = QuestionBank.from_settings(configured, HashingEmbedder())
    assert bank.collection == "mine"


def test_in_memory_url_gives_an_in_process_client() -> None:
    client = make_qdrant_client(":memory:")
    assert isinstance(client, QdrantClient)
    assert client.collection_exists("anything") is False


def test_plain_path_gives_an_on_disk_client(tmp_path: Path) -> None:
    location = tmp_path / "qdrant"
    client = make_qdrant_client(str(location))
    try:
        client.create_collection(
            "local",
            vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
        )
    finally:
        client.close()
    assert location.exists()


def test_http_url_uses_the_server_with_a_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []

    class RecordingClient:
        def __init__(self, **kwargs: object) -> None:
            calls.append(kwargs)

    monkeypatch.setattr(store_module, "QdrantClient", RecordingClient)
    make_qdrant_client("http://qdrant.local:6333")
    assert calls == [{"url": "http://qdrant.local:6333", "timeout": 10}]


def test_seed_bank_loads_every_ticket_question_and_can_be_repeated(
    tmp_path: Path, small_course: Course
) -> None:
    path = tmp_path / "tickets.json"
    expected = _write_tickets(path, small_course)
    bank = _bank()
    assert seed_bank(bank, small_course, path, recreate=False) == expected
    assert bank.count() == expected
    assert seed_bank(bank, small_course, path, recreate=True) == expected
    assert bank.count() == expected


def test_seeded_questions_keep_their_ticket_numbers(tmp_path: Path, small_course: Course) -> None:
    path = tmp_path / "tickets.json"
    _write_tickets(path, small_course, variants=2)
    bank = _bank()
    seed_bank(bank, small_course, path, recreate=False)
    found = bank.similar("альфа бета гамма", limit=10)
    assert found
    assert {p.ticket for p in found} == {1, 2}


def test_past_questions_from_tickets_are_what_gets_indexed(
    tmp_path: Path, small_course: Course
) -> None:
    tickets = TicketGenerator(MockLLM()).generate(small_course, variants=1, size=3)
    indexed = tickets_to_past_questions(tickets, small_course)
    assert [p.topic_id for p in indexed] == [q.topic_id for q in tickets[0].questions]


def test_default_tickets_file_lives_in_the_data_folder(
    real_default_tickets_path: Callable[[], Path],
) -> None:
    assert real_default_tickets_path().parts[-2:] == ("past_exams", "tickets.json")


def test_prepare_bank_is_disabled_when_rag_is_switched_off(
    settings: Settings, small_course: Course
) -> None:
    bank, status = prepare_bank(settings.model_copy(update={"rag_enabled": False}), small_course)
    assert bank is None
    assert "RAG выключен" in status


def test_prepare_bank_seeds_an_empty_collection_from_the_tickets_file(
    tmp_path: Path,
    settings: Settings,
    small_course: Course,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "tickets.json"
    expected = _write_tickets(path, small_course)
    monkeypatch.setattr(seed_module, "default_tickets_path", lambda: path)

    bank, status = prepare_bank(settings, small_course)

    assert bank is not None
    assert bank.count() == expected
    assert status.startswith("RAG: ")


def test_prepare_bank_reports_a_missing_tickets_file(
    tmp_path: Path,
    settings: Settings,
    small_course: Course,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(seed_module, "default_tickets_path", lambda: tmp_path / "absent.json")
    bank, status = prepare_bank(settings, small_course)
    assert bank is None
    assert "нет файла билетов" in status


def test_prepare_bank_reuses_a_populated_collection_without_reseeding(
    settings: Settings,
    small_course: Course,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    populated = _bank()
    populated.upsert(PAST)

    def existing(_cls: type, _settings: Settings, _embedder: object) -> QuestionBank:
        return populated

    def must_not_reseed() -> Path:
        raise AssertionError("an already populated collection must not be reseeded")

    monkeypatch.setattr(QuestionBank, "from_settings", classmethod(existing))
    monkeypatch.setattr(seed_module, "default_tickets_path", must_not_reseed)

    bank, status = prepare_bank(settings, small_course)

    assert bank is populated
    assert "RAG: 4 вопросов" in status


def test_prepare_bank_degrades_when_the_embedder_is_unavailable(
    settings: Settings, small_course: Course, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_settings: Settings) -> object:
        raise RuntimeError("модель эмбеддингов не загружена")

    monkeypatch.setattr(seed_module, "create_embedder", broken)
    bank, status = prepare_bank(settings, small_course)
    assert bank is None
    assert "RAG недоступен (RuntimeError" in status


def test_create_embedder_uses_the_hashing_provider_offline(settings: Settings) -> None:
    assert isinstance(create_embedder(settings), HashingEmbedder)


def test_openai_embedder_prefixes_batches_and_restores_order(
    fake_openai: FakeOpenAIState,
) -> None:
    configured = Settings(
        _env_file=None,
        llm_provider="mock",
        embedding_provider="openai",
        qdrant_url=":memory:",
        embedding_base_url="http://emb.local/v1",
    )
    embedder = OpenAIEmbedder(configured)
    assert embedder.dim == 4  # probed once with a query
    assert fake_openai.base_urls == ["http://emb.local/v1"]

    vectors = embedder.embed_documents([f"текст {i}" for i in range(40)])

    assert len(vectors) == 40
    assert [len(batch) for _, batch in fake_openai.embedding_calls] == [1, 32, 8]
    assert fake_openai.embedding_calls[0][1] == ["search_query: probe"]
    assert fake_openai.embedding_calls[1][1][0] == "search_document: текст 0"
    assert vectors[0][0] == float(len("search_document: текст 0"))
    assert vectors[39][0] == float(len("search_document: текст 39"))


def test_create_embedder_builds_the_openai_embedder_for_the_openai_provider(
    fake_openai: FakeOpenAIState,
) -> None:
    configured = Settings(
        _env_file=None,
        llm_provider="mock",
        embedding_provider="openai",
        qdrant_url=":memory:",
    )
    assert isinstance(create_embedder(configured), OpenAIEmbedder)
    assert fake_openai.base_urls == ["http://localhost:1234/v1"]


def test_a_collection_built_for_another_vector_size_is_reported() -> None:
    client = make_qdrant_client(":memory:")
    QuestionBank(client, HashingEmbedder(dim=8), "past").upsert(PAST)
    other = QuestionBank(client, HashingEmbedder(dim=16), "past")
    with pytest.raises(ValueError, match="размерности 8"):
        other.check_vector_size()
    with pytest.raises(ValueError, match="exam-prep seed"):
        other.upsert(PAST)


def test_prepare_bank_turns_rag_off_when_the_vector_size_does_not_match(
    settings: Settings, small_course: Course, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = make_qdrant_client(":memory:")
    QuestionBank(client, HashingEmbedder(dim=8), settings.qdrant_collection).upsert(PAST)
    monkeypatch.setattr(store_module, "make_qdrant_client", lambda _url: client)
    bank, status = prepare_bank(settings, small_course)
    assert bank is None
    assert "размерности 8" in status


def test_host_and_port_without_a_scheme_mean_a_server(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []

    class RecordingClient:
        def __init__(self, **kwargs: object) -> None:
            calls.append(kwargs)

    monkeypatch.setattr(store_module, "QdrantClient", RecordingClient)
    make_qdrant_client("localhost:6333")
    assert calls == [{"url": "http://localhost:6333", "timeout": 10}]
