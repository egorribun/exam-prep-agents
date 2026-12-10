from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from exam_prep.config import Settings, data_path, get_settings
from exam_prep.course import load_course

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_settings_read_the_exam_prep_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXAM_PREP_PASS_THRESHOLD", "5")
    monkeypatch.setenv("EXAM_PREP_RAG_TOP_K", "7")
    monkeypatch.setenv("EXAM_PREP_LLM_API_KEY", "super-secret-key")
    settings = Settings()
    assert settings.pass_threshold == 5.0
    assert settings.rag_top_k == 7
    assert settings.llm_api_key.get_secret_value() == "super-secret-key"
    assert "super-secret-key" not in repr(settings)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("EXAM_PREP_QUESTIONS_PER_TOPIC", "2"),
        ("EXAM_PREP_QUESTIONS_PER_TOPIC", "6"),
        ("EXAM_PREP_RAG_TOP_K", "0"),
        ("EXAM_PREP_LLM_TEMPERATURE", "3"),
        ("EXAM_PREP_PASS_THRESHOLD", "11"),
        ("EXAM_PREP_LLM_PROVIDER", "ollama"),
    ],
)
def test_settings_reject_out_of_range_or_unknown_values(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        Settings()


def test_embedding_requests_fall_back_to_the_llm_server(settings: Settings) -> None:
    assert settings.resolved_embedding_base_url == "http://localhost:1234/v1"
    configured = settings.model_copy(update={"embedding_base_url": "http://emb.local/v1"})
    assert configured.resolved_embedding_base_url == "http://emb.local/v1"


def test_a_dotenv_file_is_read_when_it_is_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("EXAM_PREP_RAG_TOP_K=6\n", encoding="utf-8")
    monkeypatch.setitem(Settings.model_config, "env_file", str(env_file))
    assert Settings().rag_top_k == 6


def test_get_settings_builds_once_and_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    get_settings.cache_clear()
    try:
        first = get_settings()
        assert get_settings() is first
        assert isinstance(first, Settings)
    finally:
        get_settings.cache_clear()


def test_data_path_prefers_the_data_folder_of_the_checkout() -> None:
    resolved = data_path("course.yaml").resolve()
    assert resolved == (REPO_ROOT / "data" / "course.yaml").resolve()
    assert resolved.exists()


def test_data_path_falls_back_to_the_packaged_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    path = data_path("course.yaml")
    assert path.parts[-2:] == ("_data", "course.yaml")


def test_bundled_course_loads_from_the_default_location() -> None:
    course = load_course()
    assert course.name == "LLM и мультиагентные системы"
    assert course.topics[0].id == "transformers"


def test_course_loads_from_an_explicit_file(tmp_path: Path) -> None:
    path = tmp_path / "course.yaml"
    path.write_text(
        'name: "Курс"\n'
        "days_left: 4\n"
        "topics:\n"
        "  - id: one\n"
        '    title: "Первая"\n'
        '    description: "a, b"\n',
        encoding="utf-8",
    )
    course = load_course(path)
    assert course.days_left == 4
    assert course.hours_per_day == 3.0
    assert course.topics[0].description == "a, b"


def test_course_file_with_duplicate_topic_ids_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "course.yaml"
    path.write_text(
        'name: "Курс"\ntopics:\n  - id: same\n    title: "А"\n  - id: same\n    title: "Б"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="unique"):
        load_course(path)
