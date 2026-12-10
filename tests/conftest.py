from __future__ import annotations

import os
import socket
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import openai
import pytest

from exam_prep.config import Settings
from exam_prep.course import load_course
from exam_prep.models import Course, Evaluation, Topic
from exam_prep.rag import seed as seed_module

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_DEFAULT_TICKETS_PATH = seed_module.default_tickets_path


@pytest.fixture(autouse=True)
def offline_environment(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    if request.node.get_closest_marker("live") is not None:
        return  # live tests keep the developer's own configuration
    for key in [k for k in os.environ if k.startswith("EXAM_PREP_")]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("EXAM_PREP_LLM_PROVIDER", "mock")
    monkeypatch.setenv("EXAM_PREP_EMBEDDING_PROVIDER", "hash")
    monkeypatch.setenv("EXAM_PREP_QDRANT_URL", ":memory:")
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    # tickets.json is written by `exam-prep tickets`; tests must not depend on it
    monkeypatch.setattr(
        seed_module, "default_tickets_path", lambda: tmp_path / "no-tickets" / "tickets.json"
    )


@pytest.fixture(autouse=True)
def _quiet_local_qdrant() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Payload indexes have no effect", category=UserWarning
        )
        yield


def _no_socket(*_args: object, **_kwargs: object) -> None:
    raise RuntimeError("the offline test suite must not open network connections")


@pytest.fixture(autouse=True)
def no_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("live") is None:
        monkeypatch.setattr(socket.socket, "connect", _no_socket)
        monkeypatch.setattr(socket.socket, "connect_ex", _no_socket)


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        llm_provider="mock",
        embedding_provider="hash",
        qdrant_url=":memory:",
    )


@pytest.fixture
def course() -> Course:
    return load_course()


@pytest.fixture
def small_course() -> Course:
    return Course(
        name="Мини-курс",
        days_left=7,
        hours_per_day=3.0,
        topics=[
            Topic(id="alpha", title="Альфа", description="первое понятие, второе понятие"),
            Topic(id="beta", title="Бета", description="механизм, ограничения"),
            Topic(id="gamma", title="Гамма", description="пример, сравнение"),
        ],
    )


@pytest.fixture
def real_default_tickets_path() -> Callable[[], Path]:
    """The real ``default_tickets_path``, captured before the autouse fixture patches it."""
    return ORIGINAL_DEFAULT_TICKETS_PATH


@pytest.fixture
def make_evaluation() -> Callable[..., Evaluation]:
    def build(score: int, feedback: str = "Комментарий экзаменатора.", **extra: Any) -> Evaluation:
        return Evaluation(score=score, feedback=feedback, **extra)

    return build


@dataclass
class FakeOpenAIState:
    base_urls: list[str] = field(default_factory=list)
    model_ids: list[str] = field(default_factory=lambda: ["qwen/qwen3.5-9b"])
    models_error: Exception | None = None
    embedding_calls: list[tuple[str, list[str]]] = field(default_factory=list)


class _FakeModels:
    def __init__(self, state: FakeOpenAIState) -> None:
        self._state = state

    def list(self) -> SimpleNamespace:
        if self._state.models_error is not None:
            raise self._state.models_error
        return SimpleNamespace(data=[SimpleNamespace(id=i) for i in self._state.model_ids])


class _FakeEmbeddings:
    def __init__(self, state: FakeOpenAIState) -> None:
        self._state = state

    def create(self, *, model: str, input: list[str]) -> SimpleNamespace:
        self._state.embedding_calls.append((model, list(input)))
        items = [
            SimpleNamespace(index=i, embedding=[float(len(text)), 1.0, 0.0, 0.0])
            for i, text in enumerate(input)
        ]
        return SimpleNamespace(data=list(reversed(items)))  # the server may answer out of order


class _FakeClient:
    def __init__(self, state: FakeOpenAIState, **kwargs: Any) -> None:
        state.base_urls.append(str(kwargs.get("base_url")))
        self.models = _FakeModels(state)
        self.embeddings = _FakeEmbeddings(state)


@pytest.fixture
def fake_openai(monkeypatch: pytest.MonkeyPatch) -> FakeOpenAIState:
    state = FakeOpenAIState()
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: _FakeClient(state, **kwargs))
    return state
