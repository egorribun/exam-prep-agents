from __future__ import annotations

import json
import re
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

_LEADING_THINK_RE = re.compile(r"^\s*<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    usage: UsageTracker

    def structured(
        self,
        *,
        agent: str,
        system: str,
        user: str,
        schema: type[T],
        temperature: float | None = None,
    ) -> T: ...

    def text(
        self,
        *,
        agent: str,
        system: str,
        user: str,
        temperature: float | None = None,
    ) -> str: ...


@dataclass
class AgentUsage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    repairs: int = 0


@dataclass
class UsageTracker:
    by_agent: dict[str, AgentUsage] = field(default_factory=lambda: defaultdict(AgentUsage))
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(
        self,
        agent: str,
        *,
        seconds: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        repaired: bool = False,
    ) -> None:
        with self._lock:
            u = self.by_agent[agent]
            u.calls += 1
            u.seconds += seconds
            u.prompt_tokens += prompt_tokens
            u.completion_tokens += completion_tokens
            u.repairs += int(repaired)

    @property
    def total_calls(self) -> int:
        return sum(u.calls for u in self.by_agent.values())

    @property
    def total_tokens(self) -> int:
        return sum(u.prompt_tokens + u.completion_tokens for u in self.by_agent.values())

    @property
    def total_seconds(self) -> float:
        return sum(u.seconds for u in self.by_agent.values())

    def snapshot(self) -> dict[str, dict[str, float]]:
        return {name: dict(vars(u)) for name, u in sorted(self.by_agent.items())}


def clean_completion(raw: str) -> str:
    """Strip a leading reasoning block only: the answer itself may mention ``<think>``."""
    text = raw.strip()
    leading = _LEADING_THINK_RE.match(text)
    if leading:
        return text[leading.end() :].strip()
    head, sep, tail = text.partition("</think>")
    if sep and "{" not in head and "<think>" not in head.lower():
        return tail.strip()  # the chat template swallowed the opening tag
    return text


def extract_json(raw: str) -> str:
    text = clean_completion(raw)
    fenced = _FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("{")
    if start == -1:
        return text
    try:
        _, end = json.JSONDecoder().raw_decode(text, start)
    except json.JSONDecodeError:
        last = text.rfind("}")
        return text[start : last + 1] if last > start else text[start:]
    return text[start:end]


def schema_for(model: type[BaseModel]) -> dict[str, object]:
    schema = model.model_json_schema()
    _forbid_extra(schema)
    return schema


def _forbid_extra(node: object) -> None:
    if isinstance(node, dict):
        if node.get("type") == "object" and "properties" in node:
            node.setdefault("additionalProperties", False)
        for value in node.values():
            _forbid_extra(value)
    elif isinstance(node, list):
        for value in node:
            _forbid_extra(value)


_LEVEL_PREFIX_RE = re.compile(
    r"^\s*[\[(]?\s*(basic|medium|advanced|базов\w*|средн\w*|продвинут\w*)\s*[\])]?\s*[:.\-—]\s*",
    re.IGNORECASE,
)


def clean_question_text(text: str) -> str:
    """Drop a difficulty label that small models like to prepend (``"basic: Что такое…"``)."""
    return _LEVEL_PREFIX_RE.sub("", text.strip(), count=1).strip()


def dumps(obj: object) -> str:
    if isinstance(obj, BaseModel):
        return obj.model_dump_json(exclude_none=True)
    return json.dumps(obj, ensure_ascii=False, default=str)
